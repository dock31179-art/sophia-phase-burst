import os
import math
import numpy as np
import torch


class SophiaFast173M:
    """
    14-слойный «Бриллиант» (172.92M связанных фазовых осцилляторов Курамото).
    Использует смешанную точность (FP16 2D-свёртка + FP32 фазовая решётка) и
    6-полосную дипольную оптику для кодирования траекторий трекинга (x, y, s, a, dir, twist).
    """

    def __init__(self, seed: int = 42, weights_dir: str | None = None, device: torch.device | None = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.N = 4200
        self.channels = 14
        self.active_sizes = [2400, 2800, 3200, 3600, 3900, 4100, 4200, 4200, 4100, 3900, 3600, 3200, 2800, 2400]

        self.lr_layers = torch.tensor([
            0.06000, 0.04789, 0.03822, 0.03051, 0.02435, 0.01943, 0.01551,
            0.01238, 0.00988, 0.00789, 0.00629, 0.00502, 0.00401, 0.00320
        ], device=self.device).view(self.channels, 1, 1)

        self.mem_scale = torch.tensor([
            0.05, 0.12, 0.20, 0.28, 0.36, 0.45, 0.54,
            0.63, 0.72, 0.80, 0.87, 0.92, 0.96, 0.99
        ], device=self.device).view(self.channels, 1, 1)

        self.echo_decays = torch.tensor([
            0.5134, 0.6211, 0.7165, 0.7882, 0.8465, 0.8890, 0.9200,
            0.9429, 0.9592, 0.9710, 0.9794, 0.9854, 0.9896, 0.9926
        ], device=self.device).view(self.channels, 1, 1)

        self.diamond_mask = torch.zeros((self.channels, self.N, self.N), device=self.device, dtype=torch.bool)
        for c, sz in enumerate(self.active_sizes):
            off = (self.N - sz) // 2
            self.diamond_mask.select(0, c).narrow(0, off, sz).narrow(1, off, sz).fill_(True)

        self.kernel = torch.ones((self.channels, 1, 3, 3), device=self.device, dtype=torch.float32)
        self.kernel.view(self.channels, 9).narrow(1, 4, 1).fill_(0.0)

        self.weights_dir = weights_dir
        self._build_optics_and_bridges()
        self._load_base_brain()

    def _get_3d_idx(self, c, y, x):
        return c * (self.N * self.N) + y * self.N + x

    def _build_optics_and_bridges(self):
        self.eye_bounds, self.full_dipoles = [], []
        sensor_flat_indices, sensor_coords_list = [], []

        for c, sz in enumerate(self.active_sizes):
            off = (self.N - sz) // 2
            eye_sz = max(240, sz // 11)
            strip_w = eye_sz // 6
            self.eye_bounds.append((off, eye_sz))

            grid_y = torch.arange(eye_sz, device=self.device).unsqueeze(1)
            base_dipole = torch.where(grid_y < (eye_sz // 2), 1.0, -1.0).expand(eye_sz, eye_sz).float()

            c_masks = []
            for k in range(6):
                mask = torch.zeros((eye_sz, eye_sz), device=self.device, dtype=torch.float32)
                x0 = k * strip_w
                w_len = strip_w if k < 5 else (eye_sz - x0)
                mask.narrow(1, x0, w_len).copy_(base_dipole.narrow(1, x0, w_len))
                c_masks.append(mask)

            amp_scale = 0.055 * math.exp(-c * 0.14)
            self.full_dipoles.append(torch.stack([c_masks[k] * amp_scale for k in range(6)], dim=0))

            m_size = max(240, sz // 11)
            m_start = off + sz - m_size
            sc = torch.linspace(m_start + 12, off + sz - 12, 16, device=self.device).long()
            sensor_coords_list.append(sc)

            yy, xx = torch.meshgrid(sc, sc, indexing="ij")
            flat_c = c * (self.N * self.N) + yy.reshape(-1) * self.N + xx.reshape(-1)
            sensor_flat_indices.append(flat_c)

        self.sensor_flat_idx = torch.cat(sensor_flat_indices, dim=0)

        if self.weights_dir:
            pred_file = os.path.join(self.weights_dir, "lorenz_predictor_14diamond.pt")
            if os.path.exists(pred_file):
                p_ckpt = torch.load(pred_file, map_location=self.device, weights_only=True)
                if p_ckpt.get("shortcut_src") is not None:
                    self.shortcut_src = p_ckpt.get("shortcut_src").to(self.device)
                    self.shortcut_dst = p_ckpt.get("shortcut_dst").to(self.device)
                    self.link_weights = p_ckpt.get("link_weights").to(self.device)
                    return

        bg_src, bg_dst = [], []
        for c, sz in enumerate(self.active_sizes):
            off = (self.N - sz) // 2
            per_ch = 6000 // self.channels
            bg_src.append(self._get_3d_idx(
                c,
                torch.randint(off, off + sz, (per_ch,), device=self.device),
                torch.randint(off, off + sz, (per_ch,), device=self.device),
            ))
            bg_dst.append(self._get_3d_idx(
                c,
                torch.randint(off, off + sz, (per_ch,), device=self.device),
                torch.randint(off, off + sz, (per_ch,), device=self.device),
            ))

        br_src, br_dst = [], []
        for c in range(self.channels):
            off, eye_sz = self.eye_bounds[c]
            strip_w = eye_sz // 6
            for k in range(6):
                x0, x1 = k * strip_w, ((k + 1) * strip_w if k < 5 else eye_sz)
                br_src.append(self._get_3d_idx(
                    c,
                    off + torch.randint(0, eye_sz // 2, (150,), device=self.device),
                    off + torch.randint(x0, x1, (150,), device=self.device),
                ))
                tc = (c + 1) % self.channels if (k % 2 == 0) else (c - 2) % self.channels
                t_coords = sensor_coords_list[tc]
                br_dst.append(self._get_3d_idx(
                    tc,
                    t_coords[torch.randint(0, 16, (150,), device=self.device)],
                    t_coords[torch.randint(0, 16, (150,), device=self.device)],
                ))

        self.shortcut_src = torch.cat(bg_src + br_src, dim=0)
        self.shortcut_dst = torch.cat(bg_dst + br_dst, dim=0)
        self.link_weights = torch.cat((
            torch.full((sum(x.size(0) for x in bg_src),), 0.05, device=self.device),
            torch.full((sum(x.size(0) for x in br_src),), 0.032, device=self.device),
        ), dim=0)

    def _load_base_brain(self):
        self.phases = torch.empty((self.channels, self.N, self.N), device=self.device, dtype=torch.float32)
        if self.weights_dir:
            brain_file = os.path.join(self.weights_dir, "sophia_brain_14diamond.pt")
            if os.path.exists(brain_file):
                ckpt = torch.load(brain_file, map_location="cpu", weights_only=True)
                self.base_phases = ckpt.get("phases").contiguous()
                self.base_memory = ckpt.get("memory_trace").to(self.device)
                return

        p = torch.rand((self.channels, self.N, self.N), dtype=torch.float32) * 2 * math.pi
        for c in range(self.channels):
            p.select(0, c).add_(c * 2.399963).remainder_(2 * math.pi)
        p.mul_(self.diamond_mask.cpu().float())
        self.base_phases = p.contiguous()
        self.base_memory = torch.zeros((self.channels, self.N, self.N), device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def encode_play_route(self, seq_6ch: np.ndarray) -> np.ndarray:
        """
        Прогоняет 6-канальный кинематический тензор маршрута (T, 6) через 14 слоёв
        резервуара и возвращает 70-мерный спектрально-фазовый вектор состояния.
        """
        self.phases.copy_(self.base_phases, non_blocking=True)
        phases = self.phases

        memory_trace = self.base_memory
        prev_snap = torch.zeros((self.channels, 16, 16), device=self.device, dtype=torch.float32)
        echo_buf = torch.zeros((self.channels, 16, 16), device=self.device, dtype=torch.float32)

        v_gpu = torch.from_numpy(seq_6ch).to(self.device)
        T = v_gpu.size(0)

        echo_energy = torch.empty((T, self.channels), device=self.device, dtype=torch.float32)
        coherence = torch.empty((T, self.channels), device=self.device, dtype=torch.float32)

        for t in range(T):
            v = v_gpu.select(0, t)
            for c in range(self.channels):
                off, eye_sz = self.eye_bounds[c]
                shift = (self.full_dipoles[c] * v.view(6, 1, 1)).sum(dim=0)
                phases.select(0, c).narrow(0, off, eye_sz).narrow(1, off, eye_sz).add_(shift).remainder_(2 * math.pi)

            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    p4d = phases.unsqueeze(0)
                    s_sin = torch.nn.functional.conv2d(torch.sin(p4d), self.kernel, padding=1, groups=self.channels).squeeze(0)
                    s_cos = torch.nn.functional.conv2d(torch.cos(p4d), self.kernel, padding=1, groups=self.channels).squeeze(0)
            else:
                p4d = phases.unsqueeze(0)
                s_sin = torch.nn.functional.conv2d(torch.sin(p4d), self.kernel, padding=1, groups=self.channels).squeeze(0)
                s_cos = torch.nn.functional.conv2d(torch.cos(p4d), self.kernel, padding=1, groups=self.channels).squeeze(0)

            avg_p = torch.atan2(s_sin.float(), s_cos.float())
            del p4d, s_sin, s_cos

            other_phases = torch.roll(phases, shifts=-1, dims=0)
            phases.add_(((other_phases - phases + math.pi) % (2 * math.pi) - math.pi) * 0.012)

            pf = phases.view(-1)
            ds = (torch.index_select(pf, 0, self.shortcut_src) - torch.index_select(pf, 0, self.shortcut_dst) + math.pi) % (2 * math.pi) - math.pi
            pf.index_add_(0, self.shortcut_dst, ds * self.link_weights)

            target = avg_p + (memory_trace * self.mem_scale)
            diff = (target - phases + math.pi) % (2 * math.pi) - math.pi
            phases.add_(self.lr_layers * diff).remainder_(2 * math.pi).mul_(self.diamond_mask)

            grid = torch.index_select(pf, 0, self.sensor_flat_idx).view(self.channels, 16, 16)
            grid = torch.index_select(pf, 0, self.sensor_flat_idx).view(self.channels, 16, 16)
            delta = (grid - prev_snap + math.pi) % (2 * math.pi) - math.pi
            prev_snap.copy_(grid)
            echo_buf.mul_(self.echo_decays).add_(delta)

            echo_energy.select(0, t).copy_((echo_buf * 85.0).pow(2).mean(dim=(1, 2)).sqrt())
            sin_m = torch.sin(grid).mean(dim=(1, 2))
            cos_m = torch.cos(grid).mean(dim=(1, 2))
            coherence.select(0, t).copy_(torch.sqrt(sin_m * sin_m + cos_m * cos_m))

        sig = torch.cat([
            echo_energy.mean(dim=0),
            echo_energy.max(dim=0).values,
            echo_energy.std(dim=0),
            coherence.mean(dim=0),
            coherence.min(dim=0).values,
        ], dim=0)
        return sig.cpu().numpy()

    @staticmethod
    def extract_phase_burst_index(sig_70: np.ndarray) -> float:
        """
        Вычисляет скалярный Phase-Burst Index как отношение энергии быстрых
        высокочастотных октав (слои 0..4) к инерционным октавам (слои 9..13).
        """
        fast = float(sig_70[0:5].mean())
        slow = float(sig_70[9:14].mean())
        return fast / (slow + 1e-5)
