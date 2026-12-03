"""GPU re-implementation of transformers' SeamlessM4TFeatureExtractor (w2v-BERT-2.0 front-end), batched, with per-utterance masks.
Same numerics as the numpy path (kaldi povey window, DC removal, 0.97 pre-emphasis, 512-FFT power, mel, log, per-mel mean/var norm
(ddof=1), 2-frame stacking). The HF CPU extractor was the training bottleneck (GPU ~5 % busy)."""
import numpy as np
import torch
import torch.nn.functional as F


class GPUFbank:
    def __init__(self, fx, device):
        self.win = torch.tensor(np.asarray(fx.window), dtype=torch.float32, device=device)
        self.mel = torch.tensor(np.asarray(fx.mel_filters), dtype=torch.float32, device=device)   # [257, 80]
        self.floor, self.pre, self.dev = 1.192092955078125e-07, 0.97, device

    @torch.no_grad()
    def __call__(self, waves, pad_value=1.0):
        """waves: list of 1-D float numpy arrays in [-1,1] -> (features [B, T/2, 160], attention_mask [B, T/2])"""
        B = len(waves); lens = torch.tensor([len(w) for w in waves])
        n = int(lens.max()); x = torch.zeros(B, max(n, 400), dtype=torch.float32)
        for i, w in enumerate(waves):
            x[i, : len(w)] = torch.from_numpy(np.asarray(w, dtype=np.float32))
        x = x.to(self.dev) * 32768.0
        nf = ((lens - 400) // 160 + 1).clamp(min=0)
        fr = x.unfold(1, 400, 160)                                        # [B, Fmax, 400]
        fr = fr - fr.mean(-1, keepdim=True)
        fr = torch.cat([fr[..., :1] * (1 - self.pre), fr[..., 1:] - self.pre * fr[..., :-1]], -1)
        fr = fr * self.win
        p = torch.fft.rfft(F.pad(fr, (0, 112)), dim=-1)
        p = p.real ** 2 + p.imag ** 2
        m = torch.clamp(p @ self.mel, min=self.floor).log()               # [B, Fmax, 80]
        Fm = m.shape[1]
        nfd = nf.to(self.dev)
        valid = (torch.arange(Fm, device=self.dev)[None] < nfd[:, None]).unsqueeze(-1).float()
        cnt = nfd.clamp(min=1).float()[:, None, None]
        mu = (m * valid).sum(1, keepdim=True) / cnt
        var = (((m - mu) * valid) ** 2).sum(1, keepdim=True) / (cnt - 1).clamp(min=1)
        m = (m - mu) / torch.sqrt(var + 1e-7)
        nk = (nf // 2).to(self.dev)                                        # stacked frames per utt
        Tm = Fm - (Fm % 2)
        m = m[:, :Tm].reshape(B, Tm // 2, 160)
        mask = (torch.arange(Tm // 2, device=self.dev)[None] < nk[:, None])
        m = torch.where(mask.unsqueeze(-1), m, torch.full_like(m, pad_value))
        return m, mask.long()
