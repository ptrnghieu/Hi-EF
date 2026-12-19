"""Shared style of the report figures: one font (Latin Modern, as in the text) and one colour code.

Colour code (fixed in every figure):
  PartiSet                     blue    #257de0
  ViT Baseline                 orange  #f47230
  Baseline with PartiSet feat. light orange #f9a66c (same architecture, other features)
  Vision-language model        aqua    #00b894
  other ViT configurations,
  controlled variants          grey    #a6a6a6
Sequential scales use the blue ramp; a negative difference (comparator better) is drawn in grey."""
import matplotlib as mpl

mpl.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

LM = '/usr/share/texmf/fonts/opentype/public/lm/'
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if not ('/lm/lm' in f.fname and 'lmroman10-' not in f.fname)]
for f in ('lmroman10-regular.otf', 'lmroman10-bold.otf', 'lmroman10-italic.otf', 'lmroman10-bolditalic.otf'):
    fm.fontManager.addfont(LM + f)

PS, BL, BLF, LLM, GREY = '#257de0', '#f47230', '#f9a66c', '#00b894', '#a6a6a6'
INK, INK2, RULE, GRID = '#191919', '#666666', '#9a9a9a', '#e8e8e8'
BLUES = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd',
         '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e']
FULL_W = 6.3          # text width of the report in inches (A4, margins 3 cm + 2 cm)

mpl.rcParams.update({
    'font.family': 'Latin Modern Roman', 'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5, 'legend.frameon': False,
    'axes.edgecolor': RULE, 'axes.linewidth': 0.6, 'xtick.color': '#4d4d4d', 'ytick.color': '#4d4d4d',
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.labelcolor': INK, 'text.color': INK, 'axes.titlelocation': 'left', 'axes.titlepad': 6,
    'axes.spines.top': False, 'axes.spines.right': False, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'pdf.fonttype': 3, 'mathtext.fontset': 'cm', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
    'hatch.linewidth': 0.6,
})

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


def save(fig, name, out):
    fig.savefig(f'{out}/{name}.pdf')
    plt.close(fig)
