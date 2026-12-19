# NG8 Video Finishing Studio

A ComfyUI custom node package for short reaction clips. Repair a loop by interpolating only the transition from the last frame back to the first. Save an MP4, a looping GIF with a file size limit, or both.

## Install

1. Extract the ZIP into ComfyUI's `custom_nodes` directory. Check for exactly one folder level between `custom_nodes` and `ComfyUI-NG8-Video-Finishing-Studio/__init__.py`.
2. If upgrading from the standalone prototype, move `NG8_Finishing.py` out of `custom_nodes` to avoid duplicate node registrations.
3. GIF export uses FFmpeg on PATH first. For the bundled-binary fallback, run `python -m pip install -r requirements.txt` inside this package folder using the Python environment that runs ComfyUI. ComfyUI supplies PyTorch.
4. Restart ComfyUI and drag a JSON from `workflows` onto the canvas. Select your local video in Load Video. No media or model weights are bundled.

## One canvas

Load workflows/NG8_Finishing_AIO.json. Choose your mode in NG8 Video Finishing. Use the Outputs panel to enable Save MP4, Save GIF or both. Leave save_gif enabled in the GIF settings. Turn RTX Upscale on for MP4 upscaling. It starts bypassed. Keep at least one output enabled.

This all-in-one canvas uses [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) for the switches, [ComfyUI-RIFE-TensorRT-Auto](https://github.com/huchukato/ComfyUI-RIFE-TensorRT-Auto) for motion interpolation, and NVIDIA RTX Video Super Resolution. Export only skips motion interpolation. To load the full graph without missing nodes install all three packs. Use a compatible NVIDIA GPU.

The RIFE integration calls AutoRifeTensorrt directly. Use its model loader with a resolution profile covering both dimensions. A first engine build may take time. This workflow targets ComfyUI versions with core video nodes. Look for the NG8/Video category. Output goes to `output/NG8` unless the MP4 prefix is changed.

## First test

Use a short 960 × 960 clip with similar start and end poses. Select Loop repair, 4 bridge frames, duplicate threshold 0, audio off. At 30 fps, an 81-frame input should yield 85 MP4 frames at 30 fps. In a player with repeat enabled watch the join for ghosting. If the endpoint poses differ a lot, trim to closer poses before interpolating. A repeated endpoint already present in the input can still give a pause.

## Controls

- **Loop repair** appends only the intermediate frames. It does not duplicate either endpoint. A 4-frame bridge at 24 fps adds 0.167 seconds. The MP4 player controls repeat playback.
- **Smooth** raises the frame rate while preserving duration. **Slow motion** stretches duration by the multiplier. RIFE returns (N − 1) × multiplier + 1 frames, so the calculated playback rate may be slightly below a round number. Reduce the multiplier if output would exceed 120 fps.
- **Export only** skips RIFE. **Manual duplicate threshold** defaults to 0 (off). Try 1–2 for near repeats. This compares sampled RGB pixels on a 0–255 scale and spaces survivors evenly. It can remove deliberate holds and change local audio sync.
- **Keep audio** defaults off. It retains available sound in Smooth and Export only. Loop repair adds silence during the bridge. Slow motion discards original audio but can use an external soundtrack. GIFs are always silent.
- **RTX** is bypassed in the RTX workflow. Select the RTX node and use Ctrl+B to toggle it. It affects MP4 only. GIF export takes the frames before upscaling.
- **GIF** defaults to 15 decimal MB, a 960 px maximum side and a 24 fps ceiling. The exporter retries at smaller resolutions and checks actual file size. If the limit cannot be met it raises an error. GIF delays have 10 ms precision. Disable save_gif to skip GIF output. To save only GIF, mute Save Video. Long clips can use significant RAM.

## Validation and release

Run `python tests/smoke.py` from this folder using Python with NumPy, Pillow and FFmpeg. This checks package registration, graph wiring, frame counts, and real GIF encoding with lightweight substitutes for ComfyUI, TensorRT and PyTorch. It does not test GPU inference.


## Duplicate detection

Choose Manual to apply the threshold directly (zero keeps all frames). Recommend prints a suggestion and skips removal. Auto applies the suggestion only when it finds a recurring pattern. Check the console for the threshold and frame count. A quiet scene or intentional holds can fool the heuristic. Use Manual with zero to preserve every frame.

## Matching the loop

Enable exposure and contrast matching for brightness changes at the join. Start at 0.75 strength with 7 settle frames. Color matching is optional. Set settle frames to zero to leave the opening frames untouched. All corrections default off.

## GIF metadata and limitations

Enter a relative filename prefix. Turn on metadata to store optional creator, copyright and description as a UTF-8 GIF comment. Metadata counts toward the file limit. The saved_path output returns the final file path. Some ComfyUI frontends display a video playback error for the GIF preview. Open the saved GIF directly to check playback.

The all-in-one example uses external packs for switches and acceleration. For GIF-only use with core nodes, connect Load Video to Get Video Components and connect images and fps to NG8 Save GIF Under Limit. No TensorRT is needed for that path.

## License

MIT. External tools and model weights have their own terms.

## Soundtrack and audio mixing

Version 1.1.0 adds optional external soundtrack support
directly to NG8 Video Finishing.

Connect a standard ComfyUI Load Audio node to the
soundtrack input. The file can remain connected when
external music is disabled.

### Audio controls

| Setting | Default | Function |
|---|---|---|
| enable_soundtrack | False | Enable external music |
| keep_audio | False | Preserve available original audio in Original mode |
| audio_mode | Original | Select audio processing |
| original_volume_pct | 30 | Original audio level in Mix mode |
| music_volume_pct | 100 | External soundtrack level |
| music_offset_sec | 0 | Delay music or skip its beginning |
| music_fade_in_sec | 0 | Music fade-in duration |
| music_fade_out_sec | 1.5 | Music fade-out duration |
| peak_normalize | False | Enable peak normalization |

### Audio modes

- **Original** follows keep_audio.
- **Replace** uses the external soundtrack.
- **Mix** combines available original audio with external music.
- **Mute** removes all audio.

Replace and Mix require enable_soundtrack to be enabled.
When disabled, they fall back to Original behavior.

### Recommended cinematic mix

- Enable soundtrack
- Select Mix
- Original volume 20%
- Music volume 100%
- Fade out 1.5 seconds

### Workflow connections

| Source | Destination |
|---|---|
| Video loader audio | NG8 Finishing audio |
| Load Audio | NG8 Finishing soundtrack |
| NG8 Finishing audio | Video saver audio |
| NG8 Finishing images | Video saver images |

### Features

- Conditional soundtrack loading
- Independent original and music volume controls
- Automatic soundtrack trimming and silence padding
- Sample-rate conversion when required
- Positive and negative soundtrack offsets
- Configurable fades
- Optional peak normalization
- Mono and stereo soundtrack support

GIF exports remain silent.
