"""Hindi adaptation of the character voice models (runs on CPU).

Problem: the character models (and their ContentVec/HuBERT front-end) were trained on English speech, so Hindi
consonants (retroflex, aspirated, nasal) get smeared when converted.  There is no Hindi speech in these actors'
voices to fine-tune on, so we use a *content-consistency* objective instead:

    neutral Hindi speech  --ContentVec-->  content features C_in
    C_in --enc_p(adapted)--> flow --> NSF-HiFiGAN decoder (frozen, character voice) --> audio
    audio --ContentVec--> C_out              loss_content = 1 - cos(C_out, C_in)        (Hindi words survive)
    loss_timbre = |LTAS(audio) - LTAS(original model's output)|                          (still the actor's voice)

Only the text-encoder `enc_p` of each character model is trained; the decoder/flow/speaker embedding that carry
the actor's timbre stay frozen.  Adapter weights are small and are saved in fp16.
"""
from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from autodub.rvc import convert as C

HERE = Path(__file__).resolve().parent
CORPUS_TXT = HERE / "data" / "hinglish_corpus.txt"
ADAPTER_DIR = Path(os.environ.get("AUTODUB_ADAPTER_DIR", str(HERE.parents[2] / "models" / "hindi_adapters")))
WORK = Path(os.environ.get("AUTODUB_ADAPT_WORK", "/var/tmp/rvc_adapt"))
CARRIER_VOICES = ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]
CHAR_F0 = {"spk_00": 95.0, "spk_01": 130.0, "spk_02": 156.0}


def adapter_path(spk_id: str) -> Path:
    return ADAPTER_DIR / f"{spk_id}_hindi_enc_p.pt"


def project_lines(project_json: str, holdout_every: int = 3, holdout_n: int = 40) -> tuple[list[str], list[str]]:
    p = json.load(open(project_json))
    segs = p["tracks"][0]["segments"]
    hold = {s["utt_id"] for s in segs[:holdout_n:holdout_every]}
    tr = [s["text_tgt"] for s in segs if s["utt_id"] not in hold]
    ho = [s["text_tgt"] for s in segs if s["utt_id"] in hold]
    return tr, ho


# ----------------------------------------------------------------------------------------------- data
def build_carriers(lines: list[str], tag: str) -> list[Path]:
    """Neutral Hindi carrier speech for each line, 2 different carrier voices (content is what matters)."""
    import edge_tts

    out_dir = WORK / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, t in enumerate(lines):
        for v in CARRIER_VOICES:
            jobs.append((t, v, out_dir / f"{i:03d}_{v.split('-')[2][:3]}.mp3"))

    async def run() -> None:
        sem = asyncio.Semaphore(8)

        async def one(t, v, p):
            if p.exists() and p.stat().st_size > 512:
                return
            async with sem:
                for a in range(3):
                    try:
                        await asyncio.wait_for(edge_tts.Communicate(t, v, rate="+0%").save(str(p)), 20)
                        return
                    except Exception:
                        await asyncio.sleep(0.5 * (a + 1))

        await asyncio.gather(*(one(*j) for j in jobs))

    asyncio.run(run())
    wavs = []
    for _, _, p in jobs:
        w = p.with_suffix(".wav")
        if p.exists() and p.stat().st_size > 512 and not w.exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-ac", "1", "-ar", "24000", str(w)],
                           check=True)
        if w.exists():
            wavs.append(w)
    return wavs


@torch.no_grad()
def featurize(wavs: list[Path], cache: Path) -> list[dict]:
    """Phase A: ContentVec features + carrier F0 per clip (HuBERT resident), cached to disk."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return torch.load(cache)
    items = []
    for w in wavs:
        a, sr = sf.read(str(w), dtype="float32")
        if a.size < 12000:
            continue
        prep = C.prepare(a, sr)
        feats = prep["feats"][0]                      # [T,768]
        f0 = prep["f0"]                               # 100 Hz frames (padded)
        cut = 25                                      # drop the 0.5 s reflect padding (50 Hz frames)
        feats = feats[cut:-cut].clone()
        f0 = f0[2 * cut : 2 * cut + 2 * feats.shape[0]]
        if feats.shape[0] < 30 or (f0 > 0).sum() < 20:
            continue
        items.append({"feats": feats.half(), "f0": torch.from_numpy(f0), "path": str(w)})
    torch.save(items, cache)
    return items


# ---------------------------------------------------------------------------------------------- train
def dec_forward_ckpt(dec, x: torch.Tensor, f0: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """GeneratorNSF.forward with per-upsample-stage gradient checkpointing (keeps CPU RAM < ~1 GB)."""
    from torch.utils.checkpoint import checkpoint

    har, _, _ = dec.m_source(f0, dec.upp)
    har = har.transpose(1, 2)
    x = dec.conv_pre(x) + dec.cond(g)

    def stage(i, x_, har_):
        x_ = F.leaky_relu(x_, dec.lrelu_slope)
        x_ = dec.ups[i](x_)
        x_ = x_ + dec.noise_convs[i](har_)
        xs = None
        for j in range(dec.num_kernels):
            r = dec.resblocks[i * dec.num_kernels + j](x_)
            xs = r if xs is None else xs + r
        return xs / dec.num_kernels

    for i in range(dec.num_upsamples):
        x = checkpoint(stage, i, x, har, use_reentrant=False)
    x = F.leaky_relu(x)
    return torch.tanh(dec.conv_post(x))


def _logmel_ltas(x: torch.Tensor, sr: int, mel) -> torch.Tensor:
    m = torch.log(mel(x) + 1e-5).mean(dim=-1)        # mean over time -> [n_mels]
    return m - m.mean()


def _coarse(f0: torch.Tensor) -> torch.Tensor:
    mel_min, mel_max = 1127 * math.log(1 + 50 / 700), 1127 * math.log(1 + 1100 / 700)
    mel = 1127 * torch.log(1 + f0 / 700)
    mel = torch.where(mel > 0, (mel - mel_min) * 254 / (mel_max - mel_min) + 1, mel)
    return torch.round(mel.clamp(1, 255)).long()


def _shift_f0(f0: torch.Tensor, target_med: float) -> torch.Tensor:
    v = f0[f0 > 0]
    if v.numel() < 5:
        return f0
    r = target_med / float(v.median())
    return torch.where(f0 > 0, (f0 * r).clamp(55, 400), f0)


def train_character(spk_id: str, items: list[dict], steps: int = 120, accum: int = 3, crop_frames: int = 28,
                    lr: float = 6e-5, w_timbre: float = 0.6, log=print, time_budget_s: float | None = None) -> dict:
    import torchaudio

    torch.set_num_threads(2)
    torch.manual_seed(0)
    random.seed(0)
    v = C.load_voice(spk_id)
    net, sr = v["net"], v["sr"]
    hub = C._get_hubert()
    for p_ in hub.parameters():
        p_.requires_grad_(False)
    for p_ in net.parameters():
        p_.requires_grad_(False)
    params = list(net.enc_p.emb_phone.parameters()) + list(net.enc_p.encoder.parameters()) + \
        list(net.enc_p.proj.parameters())
    for p_ in params:
        p_.requires_grad_(True)
    init = {k: t.clone() for k, t in net.enc_p.state_dict().items()}
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    mel = torchaudio.transforms.MelSpectrogram(sr, n_fft=1024, hop_length=sr // 100, n_mels=48, f_min=60,
                                               f_max=min(8000, sr // 2 - 100))

    g = torch.Generator().manual_seed(1)

    def synth(feats_t: torch.Tensor, f0_t: torch.Tensor, grad: bool) -> torch.Tensor:
        """feats_t [1,T,768] (50 Hz) -> audio [n]."""
        x = F.interpolate(feats_t.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        n = min(x.shape[1], f0_t.shape[0])
        x, f0c = x[:, :n], f0_t[:n]
        pitch = _coarse(f0c).unsqueeze(0)
        pitchf = f0c.unsqueeze(0)
        with torch.set_grad_enabled(grad):
            m_p, logs_p, x_mask = net.enc_p(x, pitch, torch.tensor([n]))
            z_p = (m_p + torch.exp(logs_p) * torch.randn(m_p.shape, generator=g) * 0.4) * x_mask
            z = net.flow(z_p, x_mask, g=net.emb_g(torch.tensor([0])).unsqueeze(-1), reverse=True)
            gg = net.emb_g(torch.tensor([0])).unsqueeze(-1)
            if grad:
                return dec_forward_ckpt(net.dec, z * x_mask, pitchf, gg)[0, 0]
            return net.dec(z * x_mask, pitchf, g=gg)[0, 0]

    # reference timbre per clip: LTAS of the ORIGINAL model's output (frozen), computed once.
    # Adjusted-F0 per clip is fixed so every step sees the same register the dub will use.
    ref = {}
    t0 = time.time()
    for i, it in enumerate(items):
        it["f0c"] = _shift_f0(it["f0"].float(), CHAR_F0[spk_id])
    hist = []
    order = list(range(len(items)))
    best = None
    opt.zero_grad()
    for step in range(steps):
        lc_acc = lt_acc = 0.0
        for _ in range(accum):
            it = items[random.choice(order)]
            T = it["feats"].shape[0]
            a = random.randint(0, max(0, T - crop_frames))
            ft = it["feats"][a : a + crop_frames].float().unsqueeze(0)
            f0t = it["f0c"][2 * a : 2 * (a + ft.shape[1])]
            if (f0t > 0).float().mean() < 0.25:
                continue
            with torch.no_grad():
                sd_now = {k: t.clone() for k, t in net.enc_p.state_dict().items()}
                net.enc_p.load_state_dict(init)
                ref_w = synth(ft, f0t, False)
                net.enc_p.load_state_dict(sd_now)
                ref_l = _logmel_ltas(ref_w, sr, mel)
                del ref_w, sd_now
            wav = synth(ft, f0t, True)
            w16 = torchaudio.functional.resample(wav, sr, 16000)
            fo, _ = hub.extract_features(w16.unsqueeze(0), num_layers=12)
            fo = fo[-1][0]
            n = min(fo.shape[0], ft.shape[1])
            e = 2 if n > 8 else 0
            sl = slice(e, n - e)
            l_c = (1 - F.cosine_similarity(fo[sl], ft[0, :n][sl], dim=-1)).mean()
            l_t = (_logmel_ltas(wav, sr, mel) - ref_l).abs().mean()
            loss = (l_c + w_timbre * l_t) / accum
            loss.backward()
            lc_acc += float(l_c.detach()) / accum
            lt_acc += float(l_t.detach()) / accum
            del wav, w16, fo, l_c, l_t, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        for gp in opt.param_groups:
            gp["lr"] = lr * (0.5 * (1 + math.cos(math.pi * (step + 1) / steps)) * 0.9 + 0.1)
        hist.append((lc_acc, lt_acc))
        if step % 5 == 0 or step == steps - 1:
            w = max(1, min(10, len(hist)))
            log(f"[{spk_id}] step {step + 1}/{steps} content {np.mean([h[0] for h in hist[-w:]]):.4f} "
                f"timbre {np.mean([h[1] for h in hist[-w:]]):.4f}  {time.time() - t0:.0f}s")
        if time_budget_s and time.time() - t0 > time_budget_s:
            log(f"[{spk_id}] time budget reached at step {step + 1}")
            break
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    sd = {k: t.half() for k, t in net.enc_p.state_dict().items()}
    torch.save({"enc_p": sd, "steps": step + 1, "hist": hist}, adapter_path(spk_id))
    return {"steps": step + 1, "first": hist[0], "last": hist[-1]}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--spk", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--crop", type=int, default=28)
    a = ap.parse_args()
    C.ensure_assets()
    tr, _ = project_lines(a.project)
    lines = [l.strip() for l in open(CORPUS_TXT, encoding="utf-8") if l.strip()] + tr
    wavs = build_carriers(lines, "train")
    items = featurize(wavs, WORK / "train_feats.pt")
    C.free_hubert()
    gc.collect()
    print(f"{len(items)} training clips", flush=True)
    res = train_character(a.spk, items, steps=a.steps, crop_frames=a.crop, time_budget_s=a.budget or None,
                          log=lambda s: print(s, flush=True))
    print("RESULT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
