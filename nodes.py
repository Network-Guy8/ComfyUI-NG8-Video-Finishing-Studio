"""NG8 finishing tools for ComfyUI, silent GIFs and optional video sound."""
import math
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import torch
import folder_paths

MODES = ["Loop repair", "Smooth", "Slow motion", "Export only"]


def interpolate(engine, frames, factor):
    import nodes
    if engine is None:
        raise ValueError("Connect (Down)load RIFE TensorRT Model to engine or select Export only.")
    cls = nodes.NODE_CLASS_MAPPINGS.get("AutoRifeTensorrt")
    if cls is None:
        raise RuntimeError("Install or enable ComfyUI-RIFE-TensorRT-Auto.")
    fn = getattr(cls(), cls.FUNCTION)
    result = fn(frames=frames, rife_trt_model=engine, multiplier=factor,
                clear_cache_after_n_frames=100, keep_model_loaded=False)
    if isinstance(result, dict):
        result = result["result"]
    out = result[0]
    expected = (len(frames)-1)*factor + 1
    if len(out) != expected:
        raise ValueError(f"Expected {expected} RIFE frames, received {len(out)}. Check TensorRT version.")
    return out.to(frames)


def deduplicate(images, threshold):
    if not threshold:
        return images
    keep = [0]
    step = max(1, min(images.shape[1:3])//192)
    small = images[:, ::step, ::step, :3]
    for i in range(1, len(images)):
        if (small[i]-small[keep[-1]]).abs().mean().item()*255 > threshold:
            keep.append(i)
    print(f"[NG8] Kept {len(keep)} of {len(images)} source frames")
    return images[keep]


def finish(images, fps, mode, bridge_frames, multiplier, duplicate_threshold, engine):
    if not len(images) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a video with frames and a positive frame rate.")
    duration = len(images)/fps
    if mode == "Export only":
        print(f"[NG8] Export only: {len(images)} original frames at {fps:.5f} fps, {duration:.3f} s")
        return images, fps
    frames = deduplicate(images, duplicate_threshold)
    if len(frames)<2:
        raise ValueError("Need two frames. Lower duplicate_threshold or choose a longer clip.")
    elif mode == "Loop repair":
        pair = frames[[-1,0]]
        bridge = interpolate(engine, pair, bridge_frames+1)[1:-1]
        out = torch.cat([frames, bridge], dim=0)
        seconds = duration + bridge_frames/(len(frames)/duration)
    else:
        out = interpolate(engine, frames, multiplier)
        seconds = duration * (multiplier if mode == "Slow motion" else 1)
    rate = len(out)/seconds
    if not 1 <= rate <= 120:
        raise ValueError(f"Output {rate:.2f} fps outside 1–120. Reduce multiplier or duplicate threshold.")
    print(f"[NG8] {mode}: {len(out)} frames at {rate:.5f} fps, {seconds:.3f} s")
    return out, rate


def _ng8_match(out, bridge, exposure, contrast, color, strength, settle):
    import numpy as np
    from PIL import Image
    if not strength or not (exposure or contrast or color):
        return out
    settle = min(settle, len(out)-bridge-2)
    if settle < 0:
        return out
    h, w = out.shape[1:3]
    rows, cols = (5, 3) if h > w*1.2 else ((3, 5) if w > h*1.2 else (4, 4))
    weights = np.array([.2126,.7152,.0722], dtype=np.float32)
    def stats(rgb):
        y = (rgb*weights).sum(axis=2)
        cells = []
        for row in np.array_split(y,rows):
            cells.append([[cell.mean(),cell.std()] for cell in np.array_split(row,cols,axis=1)])
        return y, np.array(cells,dtype=np.float32), rgb.mean(axis=(0,1))-y.mean()
    def expand(a):
        return np.asarray(Image.fromarray(a).resize((w,h), Image.Resampling.BILINEAR))
    def get(i):
        return out[i,...,:3].detach().float().cpu().numpy()
    _, left, lc = stats(get(-bridge-1))
    _, right, rc = stats(get(settle))
    # 'out' is freshly concatenated by finish(), never the source tensor.
    for i in range(-bridge,settle):
        t = (i+bridge+1)/(bridge+settle+1)
        rgb = get(i)
        y, cur, chroma = stats(rgb)
        target = left*(1-t)+right*t
        dy = np.zeros_like(y)
        if exposure:
            dy += expand(np.clip(target[:,:,0]-cur[:,:,0],-.035,.035))
        if contrast:
            gain = (target[:,:,1]+.012)/(cur[:,:,1]+.012)
            dy += (y-expand(cur[:,:,0]))*(expand(np.clip(gain,.90,1.18))-1)
        dc = np.clip(lc*(1-t)+rc*t-chroma,-.016,.016) if color else 0.
        changed = np.clip(rgb+strength*(dy[:,:,None]+dc),0,1)
        out[i,...,:3] = torch.from_numpy(changed).to(out)
    return out


def ng8_auto_threshold(images):
    import numpy as np
    n = len(images)
    if n < 12:
        return 0.0
    step = max(1, min(images.shape[1:3]) // 192)
    sample = images[:, ::step, ::step, :3].detach().float().cpu().numpy()
    def distance(i, j):
        return float(np.abs(sample[i]-sample[j]).mean()) * 255
    d = np.array([distance(i,i-1) for i in range(1,n)])
    if not np.isfinite(d).all():
        return 0.0
    ordered = np.sort(d)
    candidates = []
    for k in range(max(4,n//12),len(d)-3):
        low, high = ordered[k-1:k+1]
        if low > 12 or high < max(.2,low*1.65):
            continue
        if np.median(ordered[:k]) > 4 or np.median(ordered[k:]) < max(1., 5*low/3, 4*np.median(ordered[:k])):
            continue
        threshold = min(15.,round(float(low+.30*(high-low)),1))
        if not low < threshold < high:
            continue
        repeats = d <= threshold
        # Check the rarer event for recurring cadence across the clip.
        events = np.flatnonzero(repeats if k <= len(d)/2 else ~repeats)
        spacing = np.diff(events)
        period = np.median(spacing)
        if period < 2 or period > 12 or events[-1]-events[0] < .65*(n-1):
            continue
        if np.mean(np.abs(spacing-period)<=max(.5,period*.25)) < .80:
            continue
        if k <= len(d)/2 and low > 1.0:
            continue
        # Compare with last retained image as in the manual filter.
        last = 0
        for i, repeated in enumerate(repeats,1):
            if (distance(i,last) <= threshold) != repeated:
                break
            if not repeated:
                last = i
        else:
            candidates.append((float((high-low)/(low+1)),threshold))
    return max(candidates)[1] if candidates else 0.0


def _ng8_soundtrack(
    original, music, duration, mode,
    source_gain, music_gain, offset,
    fade_in, fade_out, normalize
):
    import numpy as np

    if mode == "Mute":
        return None

    if mode == "Original" or music is None:
        return original

    ref = original if mode == "Mix" else None

    tracks = (
        [music]
        if ref is None
        else [music, ref]
    )

    sr = max(
        int(t["sample_rate"])
        for t in tracks
    )

    if sr <= 0 or duration <= 0:
        raise ValueError(
            "Invalid sample rate or duration"
        )

    n = round(duration * sr)

    channels = max(
        t["waveform"].shape[1]
        for t in tracks
    )

    if channels not in (1, 2):
        raise ValueError(
            "Use a mono or stereo soundtrack"
        )

    out = np.zeros(
        (1, channels, n),
        dtype=np.float32
    )

    for i, audio in enumerate(tracks):

        rate = int(audio["sample_rate"])
        wave = audio["waveform"]

        if (
            rate <= 0
            or wave.ndim != 3
            or wave.shape[0] != 1
        ):
            raise ValueError(
                "Expected a single AUDIO clip "
                "with a positive sample rate"
            )

        delay = (
            round(max(0, offset) * sr)
            if i == 0 else 0
        )

        start = (
            round(max(0, -offset) * rate)
            if i == 0 else 0
        )

        if delay >= n or start >= wave.shape[-1]:

            if i == 0:
                raise ValueError(
                    "Soundtrack offset leaves "
                    "no audible samples"
                )

            continue

        size = math.ceil(
            (n - delay) * rate / sr
        )

        x = (
            wave[..., start:start + size]
            .detach()
            .cpu()
            .float()
            .numpy()
            .copy()
        )

        # Resample mismatched audio rates

        if rate != sr:

            from scipy.signal import resample_poly

            gcd = math.gcd(rate, sr)

            x = resample_poly(
                x,
                sr // gcd,
                rate // gcd,
                axis=-1
            )

        # Match final video duration

        x = x[..., :n - delay]

        # Independent volume controls

        x *= (
            music_gain if i == 0
            else source_gain
        ) / 100.0

        # Apply fades only to replacement music

        if i == 0:

            a = min(
                x.shape[-1],
                round(fade_in * sr)
            )

            b = min(
                x.shape[-1],
                round(fade_out * sr)
            )

            if a:
                x[..., :a] *= np.linspace(
                    0, 1, a,
                    dtype=np.float32
                )

            if b:
                x[..., -b:] *= np.linspace(
                    1, 0, b,
                    dtype=np.float32
                )

        out[..., delay:delay + x.shape[-1]] += x

    # Peak normalization and clipping protection

    peak = float(np.abs(out).max())

    if not math.isfinite(peak):
        raise ValueError("Non-finite audio samples")

    if peak > 0.99 or (
        normalize and peak > 1e-6
    ):
        out *= 0.99 / peak

    print(
        f"[NG8 Finishing Touch] Mode: {mode} | "
        f"Duration: {duration:.3f}s | "
        f"Sample rate: {sr} Hz | "
        f"Channels: {channels} | "
        f"Original: {source_gain}% | "
        f"Music: {music_gain}% | "
        f"Offset: {offset}s | "
        f"Fade in: {fade_in}s | "
        f"Fade out: {fade_out}s"
    )

    return {
        "waveform": torch.from_numpy(out),
        "sample_rate": sr
    }


class NG8Finish:
    CATEGORY = "NG8/Video"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE","FLOAT","AUDIO")
    RETURN_NAMES = ("images","fps","audio")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "images":("IMAGE",), "fps":("FLOAT",{"forceInput":True}),
            "mode":(MODES,),
            "bridge_frames":("INT",{"default":4,"min":1,"max":32,"tooltip":"Only for Loop repair. Adds this many interior frames."}),
            "multiplier":("INT",{"default":2,"min":2,"max":8,"tooltip":"Smooth or Slow motion only."}),
            "duplicate_threshold":("FLOAT",{"default":0.0,"min":0.0,"max":50.0,"step":0.1,"tooltip":"0 disables. Mean RGB difference on 0–255 scale. Retimes survivors evenly."}),
            "keep_audio":("BOOLEAN",{"default":False,"tooltip":"Slow motion is muted. Loop repair pads the bridge with silence."})
        },"optional":{"engine":("RIFE_TRT_MODEL",{"lazy":True}),"audio":("AUDIO",),
            "match_exposure":("BOOLEAN",{"default":False}),
            "match_contrast":("BOOLEAN",{"default":False}),
            "match_color":("BOOLEAN",{"default":False,"tooltip":"Reduce color casts near the seam."}),
            "match_strength":("FLOAT",{"default":0.75,"min":0.,"max":1.,"step":0.05}),
            "settle_frames":("INT",{"default":7,"min":0,"max":24,"tooltip":"Opening frames to correct after the bridge. Zero changes only the bridge."}),
            "duplicate_mode":(["Manual", "Recommend", "Auto"], {
                "default":"Manual",
                "tooltip":"Manual uses duplicate_threshold. Recommend prints the suggestion and leaves frames intact. Auto applies a confident suggestion or keeps all frames."}),

            "soundtrack": ("AUDIO", {"lazy": True}),

            "audio_mode": (
                ["Original", "Replace", "Mix", "Mute"],
                {
                    "default": "Original",
                    "tooltip": "Original follows keep_audio. Replace uses the soundtrack. Mix combines source audio and soundtrack. Mute removes all audio."
                }
            ),

            "original_volume_pct": (
                "FLOAT",
                {
                    "default": 30.0,
                    "min": 0.0,
                    "max": 200.0,
                    "step": 1.0,
                    "tooltip": "Original video audio volume in Mix mode."
                }
            ),

            "music_volume_pct": (
                "FLOAT",
                {
                    "default": 100.0,
                    "min": 0.0,
                    "max": 200.0,
                    "step": 1.0,
                    "tooltip": "Replacement soundtrack volume."
                }
            ),

            "music_offset_sec": (
                "FLOAT",
                {
                    "default": 0.0,
                    "min": -600.0,
                    "max": 600.0,
                    "step": 0.01,
                    "tooltip": "Positive delays music. Negative skips the beginning of the soundtrack."
                }
            ),

            "music_fade_in_sec": (
                "FLOAT",
                {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 60.0,
                    "step": 0.1,
                    "tooltip": "Soundtrack fade-in duration in seconds."
                }
            ),

            "music_fade_out_sec": (
                "FLOAT",
                {
                    "default": 1.5,
                    "min": 0.0,
                    "max": 60.0,
                    "step": 0.1,
                    "tooltip": "Soundtrack fade-out duration in seconds."
                }
            ),

            "peak_normalize": (
                "BOOLEAN",
                {
                    "default": False,
                    "tooltip": "Normalize the final mix to 99 percent peak. Excessive peaks are always reduced."
                }
            ),
            "enable_soundtrack": ("BOOLEAN", {"default": False, "tooltip": "Use external audio in Mix or Replace. Off follows keep_audio. Mute stays silent."})
        }}

    def check_lazy_status(self, mode, **kwargs):
        needed = []

        if mode != "Export only" and "engine" in kwargs and kwargs["engine"] is None:
            needed.append("engine")

        if (kwargs.get("enable_soundtrack")
                and kwargs.get("audio_mode") in ("Mix", "Replace")
                and "soundtrack" in kwargs
                and kwargs["soundtrack"] is None):
            needed.append("soundtrack")

        return needed

    def run(self, images, fps, mode, bridge_frames, multiplier, duplicate_threshold,
            keep_audio, engine=None, audio=None, match_exposure=False,
            match_contrast=False, match_color=False, match_strength=0.75, settle_frames=7,
            duplicate_mode="Manual",
            soundtrack=None,
            audio_mode="Original",
            original_volume_pct=30.0,
            music_volume_pct=100.0,
            music_offset_sec=0.0,
            music_fade_in_sec=0.0,
            music_fade_out_sec=1.5,
            peak_normalize=False, enable_soundtrack=False):
        if not enable_soundtrack or audio_mode not in ("Replace", "Mix"):
            soundtrack = None
            if audio_mode != "Mute":
                audio_mode = "Original"
        elif soundtrack is None:
            raise ValueError("Connect Load Audio or disable enable_soundtrack.")
        if mode != "Export only" and duplicate_mode != "Manual":
            suggestion = ng8_auto_threshold(images)
            duplicate_threshold = suggestion if duplicate_mode == "Auto" else 0.0
            label = f"{suggestion:.1f}" if suggestion else "no clear repeat pattern"
            print(f"[NG8] {duplicate_mode}: suggested threshold {label}, applied {duplicate_threshold:.1f}")
        out, rate = finish(images, fps, mode, bridge_frames, multiplier, duplicate_threshold, engine)
        if mode == "Loop repair":
            out = _ng8_match(out, bridge_frames, match_exposure, match_contrast,
                             match_color, match_strength, settle_frames)
        sound = None
        if (
            (
                keep_audio
                or (
                    audio_mode == "Mix"
                    and soundtrack is not None
                )
            )
            and audio is not None
            and mode != "Slow motion"
            and audio_mode != "Mute"
        ):
            sr = audio["sample_rate"]
            count = round(len(out)/rate*sr)
            wav = audio["waveform"][..., :min(count, round(len(images)/fps*sr))]
            sound = dict(audio, waveform=torch.nn.functional.pad(wav,(0,count-wav.shape[-1])))
        sound = _ng8_soundtrack(
            sound,
            soundtrack,
            len(out) / rate,
            audio_mode,
            original_volume_pct,
            music_volume_pct,
            music_offset_sec,
            music_fade_in_sec,
            music_fade_out_sec,
            peak_normalize
        )

        return out, float(rate), sound

def gif_file(images, fps, limit_mb, max_side, gif_fps, directory):
    ff = shutil.which("ffmpeg")
    if not ff:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            raise RuntimeError("Add ffmpeg to PATH or install imageio-ffmpeg in ComfyUI's Python.")
    n,h,w,_ = images.shape
    cap = int(limit_mb*1_000_000)
    side = min(max_side,max(w,h))
    if n < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("GIF export requires frames and a positive, finite fps.")
    target = min(fps,gif_fps)
    # Avoid empty output when converting a very short clip.
    if n*target/fps < 1:
        target = min(50, fps)
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        path = Path(temp)/"loop.gif"
        for attempt in range(15):
            width,height = [max(1,round(v*side/max(w,h))) for v in (w,h)]
            chain = (f"fps={target:.9f}:round=near:eof_action=pass,scale={width}:{height}:flags=lanczos,split[a][b];"
                     "[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
            cmd = [ff,"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}",
                   "-framerate",f"{fps:.9f}","-i","pipe:0","-filter_complex",chain,
                   "-loop","0","-final_delay",str(round(100/target)),str(path)]
            with tempfile.TemporaryFile() as log:
                with subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log) as proc:
                    try:
                        for frame in images:
                            proc.stdin.write((frame[...,:3].clamp(0,1)*255).round().byte().cpu().numpy().tobytes())
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
                    if proc.wait():
                        log.seek(0)
                        raise RuntimeError(log.read().decode(errors="replace")[-1500:])
            size = path.stat().st_size
            if 0 < size < cap:
                result = Path(directory)/("NG8_Loop_"+uuid.uuid4().hex[:12]+".gif")
                os.replace(path,result)
                print(f"[NG8] {result} | {width}x{height} | {size:,} bytes")
                return result
            if side <= 32:
                break
            side = max(32, int(side*min(.96, .97*math.sqrt(cap/max(1,size)))))
    raise ValueError("GIF did not fit. Lower GIF frame rate or shorten the clip.")


class NG8Gif:
    OUTPUT_NODE = True
    CATEGORY = "NG8/Video"
    FUNCTION = "save"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"forceInput": True}),
                "save_gif": ("BOOLEAN", {"default": True}),
                "limit_mb": ("FLOAT", {
                    "default": 15.0, "min": 0.1,
                    "max": 500, "step": 0.1
                }),
                "max_side": ("INT", {
                    "default": 960, "min": 64, "max": 4096
                }),
                "gif_fps": ("INT", {
                    "default": 24, "min": 1, "max": 50
                }),
            },
            "optional": {
                "filename_prefix": ("STRING", {
                    "default": "NG8/NG8_GIF"
                }),
                "embed_metadata": ("BOOLEAN", {
                    "default": True
                }),
                "creator": ("STRING", {
                    "default": "@Network_Guy8"
                }),
                "copyright": ("STRING", {
                    "default": "\u00a9 2026 @Network_Guy8"
                }),
                "description": ("STRING", {
                    "default": "AI-generated GIF"
                }),
            }
        }

    def save(self, images, fps, save_gif, limit_mb,
             max_side, gif_fps,
             filename_prefix="NG8/NG8_GIF",
             embed_metadata=True,
             creator="@Network_Guy8",
             copyright="\u00a9 2026 @Network_Guy8",
             description="AI-generated GIF"):

        if not save_gif:
            return {"ui": {"images": []}, "result": ("",)}

        root = Path(folder_paths.get_output_directory()).resolve()
        parts = filename_prefix.strip().replace(chr(92), "/").split("/")

        if any(not p or p in (".", "..") or
               any(c in '<>:"|?*' for c in p) for p in parts):
            raise ValueError("Invalid filename prefix")

        directory = root.joinpath(*parts[:-1]).resolve()
        directory.relative_to(root)
        directory.mkdir(exist_ok=True, parents=True)

        fields = [
            ("Creator", creator),
            ("Copyright", copyright),
            ("Description", description)
        ]

        comment = "\n".join(
            f"{key}: {value.strip()}"
            for key, value in fields if value.strip()
        ) if embed_metadata else ""

        raw = comment.encode("utf-8")
        extension = b""

        if raw:
            chunks = [
                raw[i:i+255] for i in range(0, len(raw), 255)
            ]
            extension = (
                b"!" + bytes([254]) +
                b"".join(bytes([len(c)]) + c for c in chunks) +
                bytes([0])
            )

        available_mb = limit_mb - len(extension) / 1_000_000

        if available_mb <= 0:
            raise ValueError("Metadata exceeds GIF size limit")

        path = gif_file(
            images, fps, available_mb,
            max_side, gif_fps, directory
        )

        if extension:
            data = path.read_bytes()

            if data[:6] != b"GIF89a":
                raise ValueError("Unexpected GIF format")

            pos = 13 + (
                3 * (2 << (data[10] & 7))
                if data[10] & 128 else 0
            )

            path.write_bytes(
                data[:pos] + extension + data[pos:]
            )

        filename = f"{parts[-1]}_{uuid.uuid4().hex[:12]}.gif"
        final = directory / filename
        os.replace(path, final)

        preview = {
            "filename": final.name,
            "subfolder": "/".join(directory.relative_to(root).parts),
            "type": "output"
        }

        print(f"[NG8 GIF] Saved: {final}")
        print(f"[NG8 GIF] Size: {final.stat().st_size / 1_000_000:.2f} MB")
        print(f"[NG8 GIF] Metadata: {embed_metadata}")

        return {
            "ui": {
                "images": [preview],
                "animated": [True]
            },
            "result": (str(final),)
        }



NODE_CLASS_MAPPINGS={"NG8Finish":NG8Finish,"NG8Gif":NG8Gif}
NODE_DISPLAY_NAME_MAPPINGS={"NG8Finish":"NG8 Video Finishing","NG8Gif":"NG8 Save GIF Under Limit"}
