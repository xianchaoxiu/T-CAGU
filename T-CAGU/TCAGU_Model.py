import os
import pickle
import time

import scipy.io as sio
import torch
import torch.nn as nn
from torch.utils.tensorboard import writer
from torchsummary import summary

import datasets
import plots
import utils
import matplotlib.pyplot as plt
import numpy as np

from functools import partial
from collections import OrderedDict
from src.cvit import CrossViT


class Mish(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * torch.tanh(torch.nn.functional.softplus(x))


def conv(in_f, out_f, kernel_size, stride=1, bias=True, pad="zero", downsample_mode="stride", Downsampler=None):
    downsampler = None
    if stride != 1 and downsample_mode != "stride":
        if downsample_mode == "avg":
            downsampler = nn.AvgPool2d(stride, stride)
        elif downsample_mode == "max":
            downsampler = nn.MaxPool2d(stride, stride)
        elif downsample_mode in ["lanczos2", "lanczos3"]:
            downsampler = Downsampler(
                n_planes=out_f, factor=stride, kernel_type=downsample_mode,
                phase=0.5, preserve_size=True
            )
        else:
            assert False
        stride = 1

    padder = None
    to_pad = int((kernel_size - 1) / 2)
    if pad == "reflection":
        padder = nn.ReflectionPad2d(to_pad)
        to_pad = 0

    convolver = nn.Conv2d(in_f, out_f, kernel_size, stride, padding=to_pad, bias=bias)
    layers = filter(lambda x: x is not None, [padder, convolver, downsampler])
    return nn.Sequential(*layers)

neighbor_band = 9  

class SimilarityKHopGCN(nn.Module):
    #相似度加权的K-hop扩散 + 多尺度加权融合
    def __init__(self, in_ch, out_ch, H, W, K=3, radius=2, emb_ch=32, 
                 sigma_f=0.8, sigma_p=2.0, mode="sum", appnp_alpha=0.1, sim="cos"):
        super().__init__()
        self.H, self.W, self.K = H, W, K
        self.radius = radius
        self.emb = nn.Conv2d(in_ch, emb_ch, 1, bias=False)
        self.lin = nn.Linear(in_ch, out_ch, bias=False)
        self.mix = nn.Parameter(torch.ones(K + 1))
        self.sigma_f = sigma_f
        self.sigma_p = sigma_p
        self.mode = mode
        self.appnp_alpha = appnp_alpha
        self.sim = sim

        self.register_buffer("edge_row", None, persistent=False)
        self.register_buffer("edge_col", None, persistent=False)
        self.register_buffer("edge_d2", None, persistent=False)
        self.register_buffer("self_ids", None, persistent=False)

    def _build_edges(self, device):
        if self.edge_row is not None and self.edge_row.device == device:
            return
        H, W = self.H, self.W
        idx = torch.arange(H * W, device=device).reshape(H, W)
        rows, cols, d2 = [], [], []
        for dy in range(-self.radius, self.radius + 1):
            for dx in range(-self.radius, self.radius + 1):
                if dy == 0 and dx == 0:
                    continue
                sy, ey = max(0, -dy), min(H, H - dy)
                sx, ex = max(0, -dx), min(W, W - dx)
                src = idx[sy:ey, sx:ex].reshape(-1)
                dst = idx[sy + dy : ey + dy, sx + dx : ex + dx].reshape(-1)
                rows.append(src)
                cols.append(dst)
                d2.append(torch.full_like(src, dy * dy + dx * dx))
                rows.append(dst)
                cols.append(src)
                d2.append(torch.full_like(src, dy * dy + dx * dx))
        self.edge_row = torch.cat(rows)
        self.edge_col = torch.cat(cols)
        self.edge_d2 = torch.cat(d2).float()
        self.self_ids = torch.arange(H * W, device=device)

    def _build_A_norm_batch(self, F_emb, device):
        row, col, d2 = self.edge_row, self.edge_col, self.edge_d2
        Fi = F_emb[row]
        Fj = F_emb[col]

        if self.sim == "cos":
            cos = (Fi * Fj).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6)
            dist_feat = 1.0 - cos
        else:
            dist_feat = (Fi - Fj).pow(2).sum(-1)

        feat_term = torch.exp(-dist_feat / (self.sigma_f + 1e-6))
        spatial_term = torch.exp(-d2 / (self.sigma_p**2 + 1e-6))
        w = feat_term * spatial_term

        N = self.H * self.W
        A_r = torch.cat([row, self.self_ids])
        A_c = torch.cat([col, self.self_ids])
        A_v = torch.cat([w, torch.ones(N, device=device)])

        deg = torch.zeros(N, device=device).index_add_(0, A_r, A_v)
        d_is = deg.clamp_min(1e-6).pow(-0.5)
        v_norm = A_v * d_is[A_r] * d_is[A_c]

        A_hat = torch.sparse_coo_tensor(
            torch.stack([A_r, A_c], 0), v_norm, (N, N)
        ).coalesce()
        return A_hat

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.H and W == self.W, "H/W mismatch"
        device = x.device
        self._build_edges(device)
        N = H * W
        F = self.emb(x)
        F = F.permute(0, 2, 3, 1).reshape(B, N, -1)
        F = torch.nn.functional.normalize(F, p=2, dim=-1)

        X = x.permute(0, 2, 3, 1).reshape(B, N, C)
        Z0 = self.lin(X)
 
        if self.mode == 'last':
            Zt = Z0
            for _ in range(self.K):
                Zt_list = []
                for b in range(B):
                    A_hat = self._build_A_norm_batch(F[b], device)
                    Zt_list.append(torch.sparse.mm(A_hat, Zt[b]))
                Zt = torch.stack(Zt_list, dim=0)
            Y = Zt
        elif self.mode == 'appnp':
            Z = Z0
            for _ in range(self.K):
                Z_list = []
                for b in range(B):
                    A_hat = self._build_A_norm_batch(F[b], device)
                    AZ = torch.sparse.mm(A_hat, Z[b])
                    Z_list.append((1 - self.appnp_alpha) * AZ + self.appnp_alpha * Z0[b])
                Z = torch.stack(Z_list, dim=0)
            Y = Z
        else:  # 'sum' (Multi-scale)
            outs = [Z0]
            Zt = Z0
            for _ in range(self.K):
                Zt_list = []
                for b in range(B):
                    A_hat = self._build_A_norm_batch(F[b], device)
                    Zt_list.append(torch.sparse.mm(A_hat, Zt[b]))
                Zt = torch.stack(Zt_list, dim=0)
                outs.append(Zt)

            w = torch.softmax(self.mix, dim=0)
            Y = sum(w[t] * outs[t] for t in range(self.K + 1))

        Y = Y.view(B, H, W, -1).permute(0, 3, 1, 2)
        return Y

class AutoEncoder(nn.Module):
    def __init__(self, A, P, L, size, patch, dim, inplans, planes, hws,
                 conv_kernels=[3, 5, 7, 9], stride=1, conv_groups=[1, 4, 4, 16],
                 use_gcn=True, gcn_layers=2, eight_neighbor=False):
        super(AutoEncoder, self).__init__()
        self.P, self.L, self.size, self.dim = P, L, size, dim
        self.use_gcn = use_gcn
        self.gcn_alpha = 0.2
        self.planes = planes
        self.inplans = inplans
        self.hws = hws
        
        # 多尺度空间卷积
        self.conv_1 = nn.Conv2d(inplans, planes, kernel_size=conv_kernels[0], 
                               padding=conv_kernels[0] // 2, stride=stride, groups=conv_groups[0])
        self.conv_2 = nn.Conv2d(inplans, planes, kernel_size=conv_kernels[1],
                               padding=conv_kernels[1] // 2, stride=stride, groups=conv_groups[1])
        self.conv_3 = nn.Conv2d(inplans, planes, kernel_size=conv_kernels[2],
                               padding=conv_kernels[2] // 2, stride=stride, groups=conv_groups[2])
        self.conv_4 = nn.Conv2d(inplans, planes, kernel_size=conv_kernels[3],
                               padding=conv_kernels[3] // 2, stride=stride, groups=conv_groups[3])
        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(L, 128, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(128, momentum=0.9),
            nn.Dropout(0.25),
            nn.LeakyReLU(),
            nn.Conv2d(128, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(64, momentum=0.9),
            nn.LeakyReLU(),
            nn.Conv2d(64, (dim * P) // patch**2, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d((dim * P) // patch**2, momentum=0.5),
        )
        
        # CrossViT多头注意力模型
        self.model = CrossViT(
            image_size=[(dim * P) // patch**2, size, size],
            num_classes=A,
            chs=[24, 32, 64, 64, 96, 128, 160, 640],
            dims=[144, 192, 240],
            depths=[2, 4, 3],
            expansion=2,
        )
        
        self.upscale = nn.Sequential(nn.Linear(dim, size**2))
        self.upsample = nn.Sequential(
            nn.Conv2d(P, planes, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(planes, momentum=0.1),
            nn.LeakyReLU(),
        )
        
        self.Decoder = nn.Sequential(
            nn.Conv2d(planes, 128, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(128, momentum=0.9),
            nn.Dropout(0.25),
            nn.LeakyReLU(),
            nn.Conv2d(128, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(64, momentum=0.9),
            nn.LeakyReLU(),
            nn.Conv2d(64, (dim * P) // patch**2, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d((dim * P) // patch**2, momentum=0.5),
            nn.LeakyReLU(),
            nn.Conv2d((dim * P) // patch**2, P, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(P, momentum=0.9),
        )
        
        self.smooth = nn.Sequential(
            nn.Conv2d(P, P, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.Softmax(dim=1),
        )
        
        self.decoder = nn.Sequential(
            nn.Conv2d(P, L, kernel_size=(1, 1), stride=(1, 1), bias=False),
            nn.ReLU(),
        )
        
        self.new1 = nn.Sequential(
            nn.Conv2d(L, planes, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(planes, momentum=0.1),
            nn.LeakyReLU(),
        )
        
        # 3D卷积处理
        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=1, kernel_size=(1, 1, 1), padding=0, stride=(1, 1, 1)),
            nn.BatchNorm3d(1),
            Mish(),
            nn.Conv3d(in_channels=1, out_channels=1, kernel_size=(neighbor_band, 5, 5),
                     padding=(int((neighbor_band - 1) / 2), 2, 2), stride=(1, 1, 1)),
            nn.BatchNorm3d(1),
            Mish(),
        )
        
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=1, kernel_size=(1, 1, 1), padding=0, stride=(1, 1, 1)),
            nn.BatchNorm3d(1),
            Mish(),
            nn.Conv3d(in_channels=1, out_channels=1, kernel_size=(neighbor_band, 3, 3),
                     padding=(int((neighbor_band - 1) / 2), 1, 1), stride=(1, 1, 1)),
            nn.BatchNorm3d(1),
            Mish(),
        )
        
        self.conv3d_3 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=1, kernel_size=(1, 1, 1),
                     padding=(0, 0, 0), stride=(1, 1, 1)),
            nn.BatchNorm3d(1),
            Mish(),
        )
        
        # GCN模块
        if self.use_gcn:
            self.gcn_alpha = 0.2
            self.gcn = nn.Sequential(
                SimilarityKHopGCN(
                    in_ch=self.planes, out_ch=self.planes, H=self.size, W=self.size,
                    K=2, radius=2, emb_ch=32, sigma_f=0.8, sigma_p=2.0,
                    mode="sum", sim="cos"
                ),
                nn.ReLU(inplace=True),
            )

    @staticmethod
    def weights_init(m):
        if type(m) == nn.Conv2d:
            nn.init.kaiming_normal_(m.weight.data)

    def forward(self, x):
        # 1. 通道转换
        x3 = self.new1(x)
        
        # 2. 3D卷积处理（空谱联合特征）
        x_3d = torch.unsqueeze(x3, 1)
        x_3d_1 = self.conv3d_1(x_3d)
        x_3d_2 = self.conv3d_2(x_3d)
        x_3d = x_3d_1 + x_3d_2
        x_3d = self.conv3d_3(x_3d)
        x_3d = torch.squeeze(x_3d, 1)
        
        # 3. 多尺度空间卷积
        x_spa1 = self.conv_1(x3)
        x_spa2 = self.conv_2(x3)
        x_spa3 = self.conv_3(x3)
        x_spa4 = self.conv_4(x3)
        out = torch.add(x_spa1, x_spa2)
        out = torch.add(out, x_spa3)
        out = torch.add(out, x_spa4)
        
        # 4. 编码器特征降维
        abuest2 = self.encoder(x)
        
        # 5. CrossViT多头注意力
        cls_emb = self.model(abuest2)
        cls_emb = cls_emb.view(1, self.P, -1)
        abuest = self.upscale(cls_emb).view(1, self.P, self.size, self.size)
        abuest = self.upsample(abuest)
        x = abuest
        
        # 6. GCN空间约束
        if self.use_gcn:
            x = x + self.gcn_alpha * self.gcn(x)
        
        # 7. 解码器生成结果
        abu_logits = self.Decoder(x)
        abu_est = self.smooth(abu_logits)
        re_result = self.decoder(abu_est)
        
        return abu_est, re_result

class NonZeroClipper(object):
    def __call__(self, module):
        if hasattr(module, "weight"):
            w = module.weight.data
            w.clamp_(1e-6, 1)

class Train_test:
    def __init__(self, dataset, device, skip_train=False, save=True):
        super(Train_test, self).__init__()
        self.skip_train = skip_train
        self.device = device
        self.dataset = dataset
        self.save = save
        self.save_dir = "trans_mod_" + dataset + "/"
        os.makedirs(self.save_dir, exist_ok=True)
        
        if dataset == "samson":
            self.P, self.L, self.col = 3, 156, 95
            self.h, self.w, self.hws, self.inplans, self.planes, self.A = (95, 95, 95, 272, 272, 150)
            self.LR, self.EPOCH = 3e-4, 300
            self.patch, self.dim = 5, 200
            self.beta, self.gamma = 1e4, 1e-2
            self.weight_decay_param = 1e-5
            self.order_abd, self.order_endmem = (0, 1, 2), (0, 1, 2)
            self.data = datasets.Data(dataset, device)
            self.loader = self.data.get_loader(batch_size=self.col**2)
            self.init_weight = self.data.get("init_weight").unsqueeze(2).unsqueeze(3).float()
        else:
            raise ValueError("Unknown dataset")

    def run(self, smry):
        net = AutoEncoder(
            P=self.P, L=self.L, size=self.col, patch=self.patch, dim=self.dim,
            inplans=self.inplans, planes=self.planes, hws=self.hws, A=self.A,
        ).to(self.device)

        if smry:
            summary(net, (1, self.L, self.col, self.col), batch_dim=None)
            return

        net.apply(net.weights_init)
        model_dict = net.state_dict()
        model_dict["decoder.0.weight"] = self.init_weight
        net.load_state_dict(model_dict)
        
        loss_func = nn.MSELoss(reduction="mean")
        loss_func2 = utils.SAD(self.L)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.LR, weight_decay=self.weight_decay_param)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.8)
        apply_clamp_inst1 = NonZeroClipper()

        if not self.skip_train:
            time_start = time.time()
            net.train()
            epo_vs_los = []
            
            for epoch in range(self.EPOCH):
                for i, (x, _) in enumerate(self.loader):
                    x = x.transpose(1, 0).view(1, -1, self.col, self.col)
                    abu_est, re_result = net(x)
                    
                    loss_re = self.beta * loss_func(re_result, x)
                    loss_sad = loss_func2(
                        re_result.view(1, self.L, -1).transpose(1, 2),
                        x.view(1, self.L, -1).transpose(1, 2)
                    )
                    loss_sad = self.gamma * torch.sum(loss_sad).float()
                    total_loss = loss_re + loss_sad
                    
                    optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), max_norm=10, norm_type=1)
                    optimizer.step()
                    net.decoder.apply(apply_clamp_inst1)

                    if epoch % 10 == 0:
                        print("Epoch:", epoch, "| train loss: %.4f" % total_loss.data,
                              "| re loss: %.4f" % loss_re.data, "| sad loss: %.4f" % loss_sad.data)

                    epo_vs_los.append(float(total_loss.data))
                scheduler.step()
            
            time_end = time.time()
            if self.save:
                with open(self.save_dir + "weights_new.pickle", "wb") as handle:
                    pickle.dump(net.state_dict(), handle)
                sio.savemat(self.save_dir + f"{self.dataset}_losses.mat", {"losses": epo_vs_los})
            print("Total computational cost:", time_end - time_start)

        else:
            with open(self.save_dir + "weights.pickle", "rb") as handle:
                net.load_state_dict(pickle.load(handle))

        # 测试评估
        net.eval()
        x = self.data.get("hs_img").transpose(1, 0).view(1, -1, self.col, self.col)
        abu_est, re_result = net(x)
        abu_est = abu_est / (torch.sum(abu_est, dim=1))
        abu_est = abu_est.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        
        target = torch.reshape(self.data.get("abd_map"), (self.col, self.col, self.P)).cpu().numpy()
        true_endmem = self.data.get("end_mem").numpy()
        est_endmem = net.state_dict()["decoder.0.weight"].cpu().numpy()
        est_endmem = est_endmem.reshape((self.L, self.P))
        
        abu_est = abu_est[:, :, self.order_abd]
        est_endmem = est_endmem[:, self.order_endmem]
        
        sio.savemat(self.save_dir + f"{self.dataset}_abd_map.mat", {"A_est": abu_est})
        sio.savemat(self.save_dir + f"{self.dataset}_endmem.mat", {"E_est": est_endmem})
        
        x = x.view(-1, self.col, self.col).permute(1, 2, 0).detach().cpu().numpy()
        re_result = re_result.view(-1, self.col, self.col).permute(1, 2, 0).detach().cpu().numpy()
        
        re = utils.compute_re(x, re_result)
        print("RE:", re)
        rmse_cls, mean_rmse = utils.compute_rmse(target, abu_est)
        print("class-wise RMSE value:")
        for i in range(self.P):
            print("class", i + 1, ":", rmse_cls[i])
        print("Mean RMSE:", mean_rmse)
        sad_cls, mean_sad = utils.compute_sad(est_endmem, true_endmem)
        print("class-wise SAD value:")
        for i in range(self.P):
            print("class", i + 1, ":", sad_cls[i])
        print("Mean SAD:", mean_sad)
        
        with open(self.save_dir + "log1.csv", "a") as file:
            file.write(f"LR: {self.LR}, WD: {self.weight_decay_param}, RE: {re:.4f}, SAD: {mean_sad:.4f}, RMSE: {mean_rmse:.4f}\n")
        
        plots.plot_abundance(target, abu_est, self.P, self.save_dir)
        plots.plot_endmembers(true_endmem, est_endmem, self.P, self.save_dir)

if __name__ == "__main__":
    pass