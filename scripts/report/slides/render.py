"""python render.py <deck.pptx> <out dir> [width]  : every slide as PNG through PowerPoint (read-only, no window)."""
import os, sys
import win32com.client
src, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
w = int(sys.argv[3]) if len(sys.argv) > 3 else 1280
os.makedirs(out, exist_ok=True)
app = win32com.client.DispatchEx("PowerPoint.Application")
try:
    pres = app.Presentations.Open(src, ReadOnly=True, Untitled=False, WithWindow=False)
    h = int(round(w * pres.PageSetup.SlideHeight / pres.PageSetup.SlideWidth))
    for i in range(1, pres.Slides.Count + 1):
        pres.Slides(i).Export(os.path.join(out, f"slide-{i:02d}.png"), "PNG", w, h)
    print(pres.Slides.Count, "slides", w, h)
    pres.Close()
finally:
    app.Quit()
