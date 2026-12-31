# MUSE

跨年贺岁短片：以五福临门海报为画面主体，做成 28 秒竖版元旦祝福视频。

## 成片

- `output/yuandan_2027_wufu.mp4`：1080×1920，24fps，含原创配乐

## 重新渲染

需要 Pillow、OpenCV、ffmpeg，以及书法字体 `MaShanZheng-Regular.ttf`、`ZCOOLXiaoWei-Regular.ttf`（可放在 `/tmp/nyfonts/`）。

```bash
python3 scripts/compose_score.py
python3 scripts/render_yuandan.py
```
