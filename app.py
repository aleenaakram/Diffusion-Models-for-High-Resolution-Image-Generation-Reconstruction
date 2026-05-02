import os
import math
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="DDPM Image Generator",
    page_icon="🌀",
    layout="wide"
)

# ─────────────────────────────────────────
# CONSTANTS  (must match your notebook)
# ─────────────────────────────────────────
IMAGE_SIZE = 128
TIMESTEPS  = 300
MODEL_PATH = "ddpm_best.pt"   # put this file next to app.py

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═════════════════════════════════════════
# MODEL DEFINITIONS  (copy from notebook)
# ═════════════════════════════════════════

class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half  = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) *
            torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class TimeEmbMLP(nn.Module):
    def __init__(self, t_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            SinusoidalTimeEmb(t_dim),
            nn.Linear(t_dim, out_dim * 4),
            nn.SiLU(),
            nn.Linear(out_dim * 4, out_dim),
        )

    def forward(self, t):
        return self.net(t)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, t_emb_dim, groups=8):
        super().__init__()
        self.norm1     = nn.GroupNorm(groups, in_ch)
        self.conv1     = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(t_emb_dim, out_ch))
        self.norm2     = nn.GroupNorm(groups, out_ch)
        self.conv2     = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.act       = nn.SiLU()
        self.skip      = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    def __init__(self, ch, groups=8):
        super().__init__()
        self.norm  = nn.GroupNorm(groups, ch)
        self.qkv   = nn.Conv2d(ch, ch * 3, 1)
        self.proj  = nn.Conv2d(ch, ch, 1)
        self.scale = ch ** -0.5

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).reshape(B, 3, C, H*W).unbind(1)
        attn = torch.bmm(q.permute(0,2,1), k) * self.scale
        attn = attn.softmax(dim=-1)
        out  = torch.bmm(v, attn.permute(0,2,1)).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 4, stride=2, padding=1)
    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x):
        return self.conv(self.up(x))


class UNet(nn.Module):
    def __init__(self, img_ch=3, base_ch=64, ch_mult=(1,2,4), t_dim=256, groups=8):
        super().__init__()
        chs = [base_ch * m for m in ch_mult]

        self.time_mlp   = TimeEmbMLP(t_dim, chs[0])
        self.init_conv  = nn.Conv2d(img_ch, chs[0], 3, padding=1)
        self.enc_blocks = nn.ModuleList()
        self.enc_down   = nn.ModuleList()

        in_ch = chs[0]
        for i, out_ch in enumerate(chs):
            self.enc_blocks.append(nn.ModuleList([
                ResBlock(in_ch, out_ch, chs[0], groups),
                ResBlock(out_ch, out_ch, chs[0], groups),
            ]))
            if i < len(chs) - 1:
                self.enc_down.append(Downsample(out_ch))
            in_ch = out_ch

        mid = chs[-1]
        self.mid1 = ResBlock(mid, mid, chs[0], groups)
        self.attn = SelfAttention(mid, groups)
        self.mid2 = ResBlock(mid, mid, chs[0], groups)

        self.dec_blocks = nn.ModuleList()
        self.dec_up     = nn.ModuleList()
        rev_chs = list(reversed(chs))
        in_ch   = rev_chs[0]
        for i, out_ch in enumerate(rev_chs):
            self.dec_blocks.append(nn.ModuleList([
                ResBlock(in_ch + out_ch, out_ch, chs[0], groups),
                ResBlock(out_ch, out_ch, chs[0], groups),
            ]))
            if i < len(rev_chs) - 1:
                self.dec_up.append(Upsample(out_ch))
            in_ch = out_ch

        self.out_norm = nn.GroupNorm(groups, chs[0])
        self.out_conv = nn.Conv2d(chs[0], img_ch, 1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        x = self.init_conv(x)
        skips = []
        for i, (r1, r2) in enumerate(self.enc_blocks):
            x = r1(x, t_emb); x = r2(x, t_emb)
            skips.append(x)
            if i < len(self.enc_down):
                x = self.enc_down[i](x)
        x = self.mid1(x, t_emb)
        x = self.attn(x)
        x = self.mid2(x, t_emb)
        for i, (r1, r2) in enumerate(self.dec_blocks):
            x = torch.cat([x, skips[-(i+1)]], dim=1)
            x = r1(x, t_emb); x = r2(x, t_emb)
            if i < len(self.dec_up):
                x = self.dec_up[i](x)
        return self.out_conv(F.silu(self.out_norm(x)))


# ═════════════════════════════════════════
# DIFFUSION HELPER
# ═════════════════════════════════════════

class GaussianDiffusion:
    def __init__(self, timesteps=300, schedule='cosine'):
        self.T = timesteps
        if schedule == 'cosine':
            steps = timesteps + 1
            t = torch.linspace(0, timesteps, steps)
            f = torch.cos(((t / timesteps) + 0.008) / 1.008 * math.pi / 2) ** 2
            f = f / f[0]
            betas = (1 - f[1:] / f[:-1]).clamp(0, 0.999)
        else:
            betas = torch.linspace(1e-4, 0.02, timesteps)

        alphas        = 1.0 - betas
        alpha_bar     = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0)

        self.betas           = betas
        self.alpha_bar       = alpha_bar
        self.sqrt_recip_abar = (1.0 / alpha_bar).sqrt()
        self.sqrt_recip_m1   = (1.0 / alpha_bar - 1).sqrt()
        self.post_var        = betas * (1 - alpha_bar_prev) / (1 - alpha_bar)
        self.post_log_var    = self.post_var.clamp(min=1e-20).log()
        self.post_coef1      = betas * alpha_bar_prev.sqrt() / (1 - alpha_bar)
        self.post_coef2      = (1 - alpha_bar_prev) * (1 - betas).sqrt() / (1 - alpha_bar)

    @staticmethod
    def _get(arr, t, shape):
        vals = arr.to(t.device).gather(0, t)
        return vals.reshape(t.shape[0], *([1] * (len(shape) - 1)))

    @torch.no_grad()
    def p_sample(self, model, xt, t_scalar):
        t = torch.full((xt.shape[0],), t_scalar, device=xt.device, dtype=torch.long)
        eps     = model(xt, t)
        c1      = self._get(self.sqrt_recip_abar, t, xt.shape)
        c2      = self._get(self.sqrt_recip_m1,   t, xt.shape)
        x0_pred = (c1 * xt - c2 * eps).clamp(-1, 1)
        mu      = (self._get(self.post_coef1, t, xt.shape) * x0_pred +
                   self._get(self.post_coef2, t, xt.shape) * xt)
        log_var = self._get(self.post_log_var, t, xt.shape)
        noise   = torch.randn_like(xt) if t_scalar > 0 else 0
        return mu + (0.5 * log_var).exp() * noise


# ═════════════════════════════════════════
# LOAD MODEL  (cached so it loads once)
# ═════════════════════════════════════════

@st.cache_resource
def load_model():
    model = UNet(img_ch=3, base_ch=64, ch_mult=(1,2,4), t_dim=256)
    if not os.path.exists(MODEL_PATH):
        return None
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


# ─────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────

def unnorm(t):
    return (t.clamp(-1, 1) + 1) / 2

def tensor_to_pil(t):
    arr = (unnorm(t.squeeze(0)).permute(1,2,0).cpu().numpy().clip(0,1)*255).astype(np.uint8)
    return Image.fromarray(arr)

def compute_metrics(img_a_pil, img_b_pil):
    a = np.array(img_a_pil).astype(np.float32) / 255.0
    b = np.array(img_b_pil).astype(np.float32) / 255.0
    psnr = psnr_metric(a, b, data_range=1.0)
    ssim = ssim_metric(a, b, data_range=1.0, channel_axis=2, win_size=7)
    return round(psnr, 4), round(ssim, 4)


# ═════════════════════════════════════════
# STREAMLIT UI
# ═════════════════════════════════════════

st.title("🌀 DDPM Image Generator")
st.caption("Denoising Diffusion Probabilistic Model — trained from scratch in PyTorch")
st.divider()

# ── Sidebar ──────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    num_steps = st.slider(
        "Denoising Steps",
        min_value=50, max_value=TIMESTEPS,
        value=TIMESTEPS, step=50,
        help="More steps = better quality but slower"
    )

    show_steps = st.checkbox("Show intermediate steps", value=True)
    n_images   = st.slider("Number of images to generate", 1, 5, 1)

    st.divider()
    st.header("📁 Model")
    uploaded = st.file_uploader(
        "Upload ddpm_best.pt (optional)",
        type=["pt"],
        help="If not uploaded, app looks for ddpm_best.pt next to app.py"
    )

    st.divider()
    st.header("📊 Compare (optional)")
    target_upload = st.file_uploader(
        "Upload target image for PSNR/SSIM",
        type=["png", "jpg", "jpeg"]
    )

    st.divider()
    st.markdown(f"""
    **Model config**
    - Architecture: U-Net 64→128→256
    - Schedule: Cosine
    - Timesteps: {TIMESTEPS}
    - Image size: {IMAGE_SIZE}×{IMAGE_SIZE}
    - Device: `{device}`
    """)

# ── Load model ────────────────────────────
if uploaded:
    import tempfile
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
    tmp.write(uploaded.read())
    tmp.close()
    model = UNet(img_ch=3, base_ch=64, ch_mult=(1,2,4), t_dim=256)
    model.load_state_dict(torch.load(tmp.name, map_location=device))
    model.to(device).eval()
    st.sidebar.success("✅ Model loaded from upload")
else:
    model = load_model()
    if model is None:
        st.error(
            "❌ `ddpm_best.pt` not found!\n\n"
            "**Option 1:** Put `ddpm_best.pt` next to `app.py`\n\n"
            "**Option 2:** Upload it from the sidebar"
        )
        st.stop()
    else:
        st.sidebar.success("✅ Model loaded from ddpm_best.pt")

diffusion = GaussianDiffusion(timesteps=TIMESTEPS, schedule='cosine')

# ── Tabs ──────────────────────────────────
tab1, tab2 = st.tabs(["🎲 Generate Images", "🎯 Reconstruct & Compare"])

# ══════════════════════════════════════════
# TAB 1 — GENERATE
# ══════════════════════════════════════════
with tab1:
    st.subheader("Generate images from pure Gaussian noise")

    if st.button("🎲 Generate", use_container_width=True, type="primary"):

        progress = st.progress(0, text="Starting reverse diffusion...")
        step_imgs_all = []

        generated_pils = []
        for img_idx in range(n_images):
            xt = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
            step_imgs = []
            collect_at = set(
                range(0, TIMESTEPS, max(TIMESTEPS // 5, 1))
            )

            with torch.no_grad():
                for t_val in reversed(range(num_steps)):
                    xt = diffusion.p_sample(model, xt, t_val)
                    pct = int(((num_steps - t_val) / num_steps) * 100)
                    progress.progress(
                        pct,
                        text=f"Image {img_idx+1}/{n_images} — step {num_steps-t_val}/{num_steps}"
                    )
                    if show_steps and t_val in collect_at:
                        step_imgs.append(tensor_to_pil(xt))

            generated_pils.append(tensor_to_pil(xt))
            step_imgs_all.append(step_imgs)

        progress.progress(100, text="Done! ✅")

        # Show final images
        st.markdown("### Generated Images")
        cols = st.columns(n_images)
        for i, (col, pil) in enumerate(zip(cols, generated_pils)):
            col.image(pil, caption=f"Generated {i+1}", use_container_width=True)
            buf = pil.tobytes()
            col.download_button(
                f"⬇️ Download {i+1}",
                data=pil.tobytes(),
                file_name=f"generated_{i+1}.png",
                mime="image/png",
                key=f"dl_{i}"
            )

        # Show intermediate steps
        if show_steps:
            st.markdown("### 🔄 Intermediate Denoising Steps (noise → image)")
            for idx, steps in enumerate(step_imgs_all):
                if steps:
                    st.caption(f"Image {idx+1}")
                    step_cols = st.columns(len(steps))
                    for j, (sc, simg) in enumerate(zip(step_cols, steps)):
                        sc.image(simg, caption=f"Step {j+1}", use_container_width=True)

        st.session_state["last_generated"] = generated_pils


# ══════════════════════════════════════════
# TAB 2 — RECONSTRUCT & COMPARE
# ══════════════════════════════════════════
with tab2:
    st.subheader("Reconstruct image & compare with target")

    if target_upload is None:
        st.info("⬅️ Upload a target image from the sidebar to use this tab.")
    else:
        target_pil = Image.open(target_upload).convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        col_a, col_b = st.columns(2)
        col_a.image(target_pil, caption="🎯 Target Image", use_container_width=True)

        if st.button("🌀 Reconstruct from Noise", use_container_width=True, type="primary"):
            prog = st.progress(0, text="Running reverse diffusion...")
            xt   = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)

            with torch.no_grad():
                for t_val in reversed(range(TIMESTEPS)):
                    xt = diffusion.p_sample(model, xt, t_val)
                    pct = int(((TIMESTEPS - t_val) / TIMESTEPS) * 100)
                    prog.progress(pct, text=f"Denoising step {TIMESTEPS - t_val}/{TIMESTEPS}")

            prog.progress(100, text="Done! ✅")
            recon_pil = tensor_to_pil(xt)

            col_b.image(recon_pil, caption="🌀 Reconstructed", use_container_width=True)
            col_b.download_button(
                "⬇️ Download Reconstructed",
                data=recon_pil.tobytes(),
                file_name="reconstructed.png",
                mime="image/png"
            )

            # Metrics
            psnr_val, ssim_val = compute_metrics(target_pil, recon_pil)
            st.divider()
            st.markdown("### 📐 Quantitative Evaluation")
            m1, m2 = st.columns(2)
            m1.metric("PSNR", f"{psnr_val} dB")
            m2.metric("SSIM", f"{ssim_val}")
            st.caption(
                "Note: DDPM is a generative model — it generates diverse samples, "
                "not pixel-perfect copies. PSNR/SSIM give a rough quality estimate."
            )