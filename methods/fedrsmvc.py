"""FedRSMVC 适配器（集中式 + 联邦化）。

论文：Federated Multi-view Clustering for Remote Sensing Data.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.data import RSDataset  # noqa: E402

NORM = "fedrsmvc-specific"


@dataclass(frozen=True)
class FedRSMVCParams:
    n_superpixels: int = 2000
    k_neighbors: int = 10
    epochs: int = 100  # 本地训练轮数 (相当于通信轮次 T)
    lr: float = 1e-3
    lam1: float = 1.0  # FCSA 权重
    lam2: float = 1.0  # WPCL 权重
    n_pc: int = 30  # PCA 降维维度


DEFAULT_PARAMS: dict[str, FedRSMVCParams] = {
    "Trento": FedRSMVCParams(n_superpixels=2000, epochs=100),
    "Augsburg": FedRSMVCParams(n_superpixels=2000, epochs=100),
    "Berlin": FedRSMVCParams(n_superpixels=4000, epochs=100),
}


def params_for(ds: RSDataset) -> FedRSMVCParams:
    return DEFAULT_PARAMS.get(ds.name, FedRSMVCParams())


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 数据预处理辅助函数 (基于官方 dataset.py 改写，适配平台接口)
# ---------------------------------------------------------------------------
def _prepare_data(ds: RSDataset, params: FedRSMVCParams):
    from vendor.fedrsmvc.utils.superpixel_utils import HSI_to_superpixels, extract_superpixel_features, \
        create_spixel_graph

    v0_img = ds.cubes[0]
    rgb = v0_img[:, :, :3] if v0_img.shape[2] >= 3 else v0_img

    # ================= 🌟 必须加入的转换代码 🌟 =================
    # 确保是 0-255 的 uint8 类型 (OpenCV 的硬性要求)
    rgb_min, rgb_max = rgb.min(), rgb.max()
    if rgb_max > rgb_min:
        rgb = (rgb - rgb_min) / (rgb_max - rgb_min) * 255.0
    rgb = rgb.astype(np.uint8)
    # ==========================================================

    sp_labels = HSI_to_superpixels(rgb, n_superpixels=params.n_superpixels, save_path=None)

    clients_data = []
    for v in range(ds.n_views):
        img = ds.cubes[v]
        sp_features = extract_superpixel_features(img, sp_labels, mode='mean_std')
        adj, _, _ = create_spixel_graph(img, sp_labels, params.k_neighbors)
        clients_data.append({
            'x': torch.from_numpy(sp_features).float(),
            'adj': torch.from_numpy(adj).float(),
            'sp_labels': sp_labels
        })
    return clients_data, sp_labels


def _map_sp_to_pixels(sp_pred: np.ndarray, sp_labels: np.ndarray, H: int, W: int) -> np.ndarray:
    """将超像素的预测标签映射回原始像素。"""
    labels_2d = np.zeros((H, W), dtype=np.int32)
    for i, sp_id in enumerate(np.unique(sp_labels)):
        if sp_id == 0: continue  # 假设 0 是背景，根据实际情况调整
        labels_2d[sp_labels == sp_id] = sp_pred[i]
    # 按照平台要求，展开为 F 序 (列优先)
    return labels_2d.flatten(order='F')


# ---------------------------------------------------------------------------
# 单视图本地统计量工具（P_v, C_v, sigma_v），全部 detach 输出，
# 供跨视图使用，避免二次 backward 时穿越已释放的计算图。
# ---------------------------------------------------------------------------
def _local_stats(model, x, adj, n_classes, seed, device):
    """前向一次模型，返回 (H_v_tensor, x_hat_tensor, P_v, C_v, sigma_v)。

    H_v_tensor / x_hat_tensor 保留计算图（用于重建 loss）；
    P_v / C_v / sigma_v 全部 detach，视为"常量统计量"。
    """
    from sklearn.cluster import KMeans

    H_v = model.encoder(x, adj)
    H_v_tensor = H_v[0] if isinstance(H_v, tuple) else H_v
    x_hat = model.decoder(H_v_tensor, adj)
    x_hat_tensor = x_hat[0] if isinstance(x_hat, tuple) else x_hat

    with torch.no_grad():
        H_np = H_v_tensor.detach().cpu().numpy()
        kmeans = KMeans(n_clusters=n_classes, n_init=10, random_state=seed).fit(H_np)
        P_v = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(device)

        dist = torch.cdist(H_v_tensor.detach(), P_v)  # (N, K)
        S_v = F.softmax(-dist, dim=1)                 # (N, K)
        C_v = torch.mm(S_v.t(), S_v)                  # (K, K)
        C_v = F.normalize(C_v, p='fro')               # (K, K)

        dist_sq = dist ** 2
        sigma_v = dist_sq.mean(dim=0)                 # (K,)

    return H_v_tensor, x_hat_tensor, P_v.detach(), C_v.detach(), sigma_v.detach()


# ---------------------------------------------------------------------------
# 集中式
# ---------------------------------------------------------------------------
def run_fedrsmvc(ds: RSDataset, seed: int = 0, params: FedRSMVCParams | None = None, verbose: bool = False):
    from vendor.fedrsmvc.models import get_model
    from vendor.fedrsmvc.utils.loss import Wasserstein_Prototype_Contrastive_Loss

    params = params or params_for(ds)
    device = _device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    clients_data, sp_labels = _prepare_data(ds, params)
    n_samples = clients_data[0]['x'].shape[0]

    # 🌟 统一输入维度：为了和联邦版对齐，强行让所有视图使用第一个视图的维度
    unified_n_input = clients_data[0]['x'].shape[1]
    for v in range(ds.n_views):
        if clients_data[v]['x'].shape[1] < unified_n_input:
            pad_size = unified_n_input - clients_data[v]['x'].shape[1]
            clients_data[v]['x'] = torch.nn.functional.pad(clients_data[v]['x'], (0, pad_size))
        elif clients_data[v]['x'].shape[1] > unified_n_input:
            clients_data[v]['x'] = clients_data[v]['x'][:, :unified_n_input]

    models = []
    optimizers = []
    for v in range(ds.n_views):
        model = get_model('IGAE', gae_n_enc_1=64, gae_n_enc_2=32, gae_n_enc_3=16,
                          gae_n_dec_1=16, gae_n_dec_2=32, gae_n_dec_3=64,
                          n_input=unified_n_input, n_samples=n_samples).to(device)
        models.append(model)
        optimizers.append(torch.optim.Adam(model.parameters(), lr=params.lr, weight_decay=1e-5))

    wpcl_loss = Wasserstein_Prototype_Contrastive_Loss(
        temperature_tau=0.1, lambda_sigma=1.0, use_cosine_base=True
    ).to(device)

    # 缓存最后一次 P_list，用于最终推理
    P_list_final = None

    for epoch in range(params.epochs):
        P_list, C_list, sigma_list = [], [], []

        for v in range(ds.n_views):
            models[v].train()
            optimizers[v].zero_grad()

            x = clients_data[v]['x'].to(device)
            adj = clients_data[v]['adj'].to(device)

            H_v_tensor, x_hat_tensor, P_v, C_v, sigma_v = _local_stats(
                models[v], x, adj, ds.n_classes, seed, device
            )
            L_rec = F.mse_loss(x, x_hat_tensor)

            # 跨视图损失只使用 detached 的 P/C/sigma，不会二次穿图
            if v > 0:
                L_fcsa = F.mse_loss(P_list[0], P_v) + F.mse_loss(C_list[0], C_v)
                L_wpcl = wpcl_loss(P_v, P_list[0], sigma_v, sigma_list[0])
                total_loss = L_rec + params.lam1 * L_fcsa + params.lam2 * L_wpcl
            else:
                total_loss = L_rec

            total_loss.backward()
            optimizers[v].step()

            P_list.append(P_v)
            C_list.append(C_v)
            sigma_list.append(sigma_v)

        P_list_final = P_list  # 最后一次的 P_list 用于推理

    # 最终推理：用每个视图自己的 P_v
    with torch.no_grad():
        S_sum = torch.zeros(n_samples, ds.n_classes).to(device)
        for v in range(ds.n_views):
            models[v].eval()
            x = clients_data[v]['x'].to(device)
            adj = clients_data[v]['adj'].to(device)
            H_v = models[v].encoder(x, adj)
            H_v_tensor = H_v[0] if isinstance(H_v, tuple) else H_v
            P_v = P_list_final[v] if P_list_final is not None else None
            if P_v is None:
                # 极端情况：epochs=0
                from sklearn.cluster import KMeans
                kmeans = KMeans(n_clusters=ds.n_classes, n_init=10, random_state=seed).fit(
                    H_v_tensor.cpu().numpy()
                )
                P_v = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(device)
            dist = torch.cdist(H_v_tensor, P_v)
            S_sum += F.softmax(-dist, dim=1)
        S_final = S_sum / ds.n_views
        sp_pred = torch.argmax(S_final, dim=1).cpu().numpy()

    labels = _map_sp_to_pixels(sp_pred, sp_labels, ds.H, ds.W)
    detail = {"runtime_s": time.time() - t0, "norm": NORM}
    return labels, detail


# ---------------------------------------------------------------------------
# 联邦
# ---------------------------------------------------------------------------
def run_fedrsmvc_federated(ds: RSDataset, part, seed: int = 0, params: FedRSMVCParams | None = None,
                           verbose: bool = False):
    from vendor.fedrsmvc.models import get_model
    from vendor.fedrsmvc.utils.loss import Wasserstein_Prototype_Contrastive_Loss
    from vendor.fedrsmvc.utils.alignment import alignment, euclidean_dist
    from sklearn.cluster import KMeans

    params = params or params_for(ds)
    device = _device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    clients_data, sp_labels = _prepare_data(ds, params)
    V = ds.n_views
    n_samples = clients_data[0]['x'].shape[0]

    # 🌟 统一输入维度
    unified_n_input = clients_data[0]['x'].shape[1]
    for v in range(V):
        if clients_data[v]['x'].shape[1] < unified_n_input:
            pad_size = unified_n_input - clients_data[v]['x'].shape[1]
            clients_data[v]['x'] = torch.nn.functional.pad(clients_data[v]['x'], (0, pad_size))
        elif clients_data[v]['x'].shape[1] > unified_n_input:
            clients_data[v]['x'] = clients_data[v]['x'][:, :unified_n_input]

    clients = []
    for v in range(V):
        model = get_model('IGAE', gae_n_enc_1=64, gae_n_enc_2=32, gae_n_enc_3=16,
                          gae_n_dec_1=16, gae_n_dec_2=32, gae_n_dec_3=64,
                          n_input=unified_n_input, n_samples=n_samples).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=params.lr, weight_decay=1e-5)
        clients.append({'model': model, 'opt': opt, 'data': clients_data[v]})

    global_model = get_model('IGAE', gae_n_enc_1=64, gae_n_enc_2=32, gae_n_enc_3=16,
                             gae_n_dec_1=16, gae_n_dec_2=32, gae_n_dec_3=64,
                             n_input=unified_n_input, n_samples=n_samples).to(device)
    global_params = global_model.state_dict()

    wpcl_loss = Wasserstein_Prototype_Contrastive_Loss(
        temperature_tau=0.1, lambda_sigma=1.0, use_cosine_base=True
    ).to(device)

    comm_rounds = params.epochs
    comm_per_round = 0

    P_list_final = None

    for epoch in range(comm_rounds):
        P_list, C_list, sigma_list = [], [], []

        # ---------------- 客户端本地更新 ----------------
        for v in range(V):
            client = clients[v]
            client['model'].load_state_dict(global_params, strict=False)
            client['model'].train()

            x = client['data']['x'].to(device)
            adj = client['data']['adj'].to(device)

            # Step 1: 重建 loss 更新 encoder
            client['opt'].zero_grad()
            H_v_tensor, x_hat_tensor, P_v, C_v, sigma_v = _local_stats(
                client['model'], x, adj, ds.n_classes, seed, device
            )
            L_rec = F.mse_loss(x, x_hat_tensor)
            L_rec.backward()
            client['opt'].step()

            # Step 2: WPCL / FCSA 对齐损失（仅对 v>0，参照全部 detached）
            if v > 0:
                client['opt'].zero_grad()

                # 重新前向一次，让 H_v2 保留计算图
                H_v2 = client['model'].encoder(x, adj)
                H_v2_tensor = H_v2[0] if isinstance(H_v2, tuple) else H_v2

                # kmeans 原型基准（detached，作为对齐锚点）
                with torch.no_grad():
                    H_np2 = H_v2_tensor.detach().cpu().numpy()
                    kmeans2 = KMeans(n_clusters=ds.n_classes, n_init=10,
                                     random_state=seed).fit(H_np2)
                    P_v_base = torch.tensor(
                        kmeans2.cluster_centers_, dtype=torch.float32, device=device
                    )                                                # (K, d) 常量

                    dist_assign = torch.cdist(H_v2_tensor.detach(), P_v_base)
                    assign = F.softmax(-dist_assign, dim=1)          # (N, K) 常量

                # 可导的软原型：P_v = assign^T @ H_v2_tensor，梯度回传到 encoder
                P_v = F.normalize(torch.mm(assign.t(), H_v2_tensor), p=2, dim=1)  # (K, d)

                # 可导的 sigma：用 H_v2_tensor 与 detached P_v_base 计算
                dist_sq_g = (torch.cdist(H_v2_tensor, P_v_base) ** 2)             # (N, K)
                sigma_v = dist_sq_g.mean(dim=0)                                   # (K,)

                # 对齐矩阵作为常量权重
                with torch.no_grad():
                    D = euclidean_dist(P_list[0], P_v_base)
                    M_vu = alignment(D)
                    M_vu_norm = F.normalize(M_vu, p=2, dim=1)

                # 对齐：P_v、sigma_v 带梯度；参照 detach
                P_aligned = torch.matmul(M_vu, P_v)                               # (K, d)
                sigma_aligned = (M_vu_norm @ sigma_v.unsqueeze(1)).squeeze(1)     # (K,)

                L_wpcl = wpcl_loss(
                    P_aligned, P_list[0], sigma_aligned, sigma_list[0]
                )
                # 防御：若 loss.py 内部 detach 导致没梯度，跳过这一步
                if L_wpcl.requires_grad:
                    L_wpcl.backward()
                    client['opt'].step()

            # 缓存 detach 后的统计量供跨视图 / 下一轮使用
            P_list.append(P_v.detach())
            C_list.append(C_v.detach())
            sigma_list.append(sigma_v.detach())
            comm_per_round += (ds.n_classes * 64 + ds.n_classes * ds.n_classes + 1) * 4

        # ---------------- 服务器聚合 ----------------
        with torch.no_grad():
            new_params = {}
            for k in global_params.keys():
                new_params[k] = torch.mean(
                    torch.stack([clients[v]['model'].state_dict()[k] for v in range(V)]), dim=0
                )
            global_params = new_params
            global_model.load_state_dict(global_params)

        P_list_final = P_list

    # ---------------- 最终推理 ----------------
    with torch.no_grad():
        S_sum = torch.zeros(n_samples, ds.n_classes).to(device)
        for v in range(V):
            global_model.load_state_dict(clients[v]['model'].state_dict())
            global_model.eval()
            x = clients_data[v]['x'].to(device)
            adj = clients_data[v]['adj'].to(device)
            H_v = global_model.encoder(x, adj)
            H_v_tensor = H_v[0] if isinstance(H_v, tuple) else H_v

            if P_list_final is not None:
                P_v = P_list_final[v]
            else:
                kmeans = KMeans(n_clusters=ds.n_classes, n_init=10, random_state=seed).fit(
                    H_v_tensor.cpu().numpy()
                )
                P_v = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32).to(device)

            dist = torch.cdist(H_v_tensor, P_v)
            S_sum += F.softmax(-dist, dim=1)
        S_final = S_sum / V
        sp_pred = torch.argmax(S_final, dim=1).cpu().numpy()

    labels = _map_sp_to_pixels(sp_pred, sp_labels, ds.H, ds.W)
    detail = {
        "runtime_s": time.time() - t0,
        "norm": NORM,
        "partition": getattr(part, "shape", "view"),
        "n_clients": V,
        "comm_bytes": comm_per_round * comm_rounds,
        "comm_rounds": comm_rounds,
        "comm_per_client_per_round": comm_per_round,
    }
    return labels, detail