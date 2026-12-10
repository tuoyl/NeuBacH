"""Helpers to add slides to a copy of the user's deck through PowerPoint itself (COM), in the deck's own style."""
import os

import win32com.client

FONT = "微软雅黑"
NAVY, DARK, PILL, ORANGE, CYAN, INK, MUTED, PALE, WHITE = "0D59A7", "0B1E3D", "13447F", "ED7D31", "1FB5D4", "1F2937", "5B6472", "EEF3FA", "FFFFFF"


def rgb(h):
    return int(h[4:6] + h[2:4] + h[0:2], 16)


class Deck:
    def __init__(self, path):
        self.app = win32com.client.DispatchEx("PowerPoint.Application")
        self.pres = self.app.Presentations.Open(os.path.abspath(path), WithWindow=False)

    def close(self, save_as=None):
        try:
            if save_as:
                self.pres.SaveAs(os.path.abspath(save_as))
            self.pres.Close()
        finally:
            self.app.Quit()

    def layout(self, like):
        return self.pres.Slides(like).CustomLayout

    def slide(self, index, title, layout):
        s = self.pres.Slides.AddSlide(index, layout)
        s.Shapes.Title.TextFrame.TextRange.Text = title
        return s

    @staticmethod
    def text(s, x, y, w, h, runs, size=16, color=INK, bold=False, align=1, anchor=1, spacing=None, name=None, bullet=False, after=0):
        """runs: a string, or a list of paragraphs; a paragraph is a string or a list of (text, {size, color, bold})."""
        box = s.Shapes.AddTextbox(1, x, y, w, h)
        if name:
            box.Name = name
        tf = box.TextFrame
        tf.WordWrap = True
        tf.AutoSize = 0
        tf.MarginLeft = tf.MarginRight = 4
        tf.MarginTop = tf.MarginBottom = 2
        tf.VerticalAnchor = anchor                      # 1 top, 3 middle, 4 bottom
        paras = [runs] if isinstance(runs, str) else runs
        flat = ["".join(t for t, _ in p) if not isinstance(p, str) else p for p in paras]
        tr = tf.TextRange
        tr.Text = "\r".join(flat)
        tr.Font.Name = FONT
        tr.Font.NameFarEast = FONT
        tr.Font.Size = size
        tr.Font.Bold = bold
        tr.Font.Color.RGB = rgb(color)
        tr.ParagraphFormat.Alignment = align            # 1 left, 2 centre, 3 right
        if spacing:
            tr.ParagraphFormat.SpaceWithin = spacing
        if after:
            tr.ParagraphFormat.SpaceAfter = after
        if bullet:
            tr.ParagraphFormat.Bullet.Visible = True
            tr.ParagraphFormat.Bullet.Character = 8226
            tr.ParagraphFormat.Bullet.Font.Color.RGB = rgb(NAVY)
            tf.Ruler.Levels(1).FirstMargin = 0
            tf.Ruler.Levels(1).LeftMargin = 14
        start = 1
        for p, f in zip(paras, flat):
            if not isinstance(p, str):
                k = start
                for t, o in p:
                    if o and t:
                        r = tr.Characters(k, len(t))
                        if "size" in o:
                            r.Font.Size = o["size"]
                        if "color" in o:
                            r.Font.Color.RGB = rgb(o["color"])
                        if "bold" in o:
                            r.Font.Bold = o["bold"]
                    k += len(t)
            start += len(f) + 1
        tf.AutoSize = 0
        box.Left, box.Top, box.Width, box.Height = x, y, w, h      # a new text box shrinks to one line: put the frame back
        return box

    @staticmethod
    def card(s, x, y, w, h, fill=WHITE, radius=0.06, shadow=True, line=None, name=None, shape=5):
        c = s.Shapes.AddShape(shape, x, y, w, h)
        if name:
            c.Name = name
        c.Fill.ForeColor.RGB = rgb(fill)
        c.Fill.Solid()
        if line:
            c.Line.ForeColor.RGB = rgb(line)
            c.Line.Weight = 0.75
        else:
            c.Line.Visible = False
        if shape == 5:
            c.Adjustments[1] = radius
        if shadow:
            sh = c.Shadow
            sh.Visible = True
            sh.OffsetX, sh.OffsetY, sh.Blur, sh.Transparency = 0, 2, 8, 0.78
            sh.ForeColor.RGB = rgb("000000")
        else:
            c.Shadow.Visible = False
        return c

    @staticmethod
    def pill(s, x, y, w, h, label, fill=PILL, size=14, color=WHITE):
        c = Deck.card(s, x, y, w, h, fill=fill, radius=0.5, shadow=False)
        tf = c.TextFrame
        tf.MarginLeft = tf.MarginRight = 2
        tf.MarginTop = tf.MarginBottom = 0
        tf.WordWrap = True
        tr = tf.TextRange
        tr.Text = label
        tr.Font.Name = tr.Font.NameFarEast = FONT
        tr.Font.Size, tr.Font.Bold = size, True
        tr.Font.Color.RGB = rgb(color)
        tr.ParagraphFormat.Alignment = 2
        tf.VerticalAnchor = 3
        return c

    @staticmethod
    def picture(s, path, x, y, w=None, h=None, name=None):
        p = s.Shapes.AddPicture(os.path.abspath(path), False, True, x, y, -1, -1)
        p.LockAspectRatio = True
        if w and h:
            scale = min(w / p.Width, h / p.Height)
            p.Width = p.Width * scale
            p.Left, p.Top = x + (w - p.Width) / 2, y + (h - p.Height) / 2
        elif w:
            p.Width = w
        elif h:
            p.Height = h
        if name:
            p.Name = name
        return p

    @staticmethod
    def arrow(s, x1, y1, x2, y2, color=NAVY, weight=1.75):
        ln = s.Shapes.AddLine(x1, y1, x2, y2)
        ln.Line.ForeColor.RGB = rgb(color)
        ln.Line.Weight = weight
        ln.Line.EndArrowheadStyle = 2
        return ln

    @staticmethod
    def notes(s, text):
        s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = text
