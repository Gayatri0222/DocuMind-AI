"""Lavender / pink / peach / cream theme. The font is bundled, so it works offline."""
import base64
from pathlib import Path

FONT = base64.b64encode((Path(__file__).parent / "assets" / "PlusJakartaSans.woff2").read_bytes()).decode()

CSS = """
<style>
@font-face { font-family: 'PJS'; font-weight: 200 800; font-display: swap;
  src: url(data:font/woff2;base64,__FONT__) format('woff2'); }
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp input, .stApp textarea, .stApp button {
  font-family: 'PJS', 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif; }
.stApp { background: #FAF9F6; color: #2E2A4F; }
.stApp p, .stApp li { font-size: .97rem; line-height: 1.6; }
header[data-testid="stHeader"] { background: transparent; height: 2.5rem; }
.block-container { max-width: 1280px; padding: 1.4rem 2rem 1rem; }

.hero { background: linear-gradient(115deg, #E4DCFF 0%, #FBE0EF 55%, #FFE8D6 100%); border-radius: 18px;
  padding: .85rem 1.4rem; display: flex; justify-content: space-between; align-items: center;
  gap: 1rem; flex-wrap: wrap; box-shadow: 0 10px 28px rgba(124,92,196,.16); }
.hero .title { font-size: 1.75rem; font-weight: 800; color: #2E2A4F; letter-spacing: -.02em; }
.hero .title span { color: #7C5CC4; }
.hero .sub { color: #2E2A4F; font-size: .93rem; }
.pill { background: #FFFFFF; border-radius: 999px; padding: .3rem .8rem; font-size: .82rem; font-weight: 700; color: #2E2A4F; }

.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: .7rem; margin: .1rem 0; }
.stat { background: #FFFFFF; border: 1px solid #E4DCFF; border-radius: 14px; padding: .45rem .9rem; }
.stat b { font-size: 1.3rem; color: #7C5CC4; margin-right: .45rem; }
.stat span { font-size: .85rem; font-weight: 600; }

.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; }
.card { background: #FFFFFF; border: 1px solid #E4DCFF; border-top: 5px solid #E4DCFF; border-radius: 16px;
  padding: 1.2rem; box-shadow: 0 4px 14px rgba(46,42,79,.06); }
.card b { display: block; font-size: 1.1rem; margin-bottom: .3rem; }
.card:nth-child(2) { border-top-color: #FBE0EF; }
.card:nth-child(3) { border-top-color: #FFE8D6; }

.chip { display: inline-block; background: #E4DCFF; border-radius: 999px; padding: .2rem .7rem;
  margin: 0 .35rem .4rem 0; font-size: .85rem; font-weight: 600; }
.chip.pink { background: #FBE0EF; } .chip.peach { background: #FFE8D6; }
.source { background: #FFFFFF; border: 1px solid #E4DCFF; border-left: 4px solid #7C5CC4; border-radius: 10px;
  padding: .55rem .75rem; margin-bottom: .5rem; font-size: .88rem; }
.source .head { font-weight: 700; margin-bottom: .25rem; }
.source .text { white-space: pre-wrap; max-height: 9rem; overflow-y: auto; line-height: 1.5; }
.notice { background: #FFE8D6; border-radius: 12px; padding: .55rem .8rem; font-size: .9rem; font-weight: 600; margin-bottom: .4rem; }

section[data-testid="stSidebar"] { background: #EFEAFF; }
[data-testid="stSidebarHeader"] { height: 2rem; margin-bottom: 0; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: .55rem; }
section[data-testid="stSidebar"] h2 { font-size: 1.2rem; padding: 0; }
section[data-testid="stSidebar"] h3 { font-size: 1rem; padding: 0; }
[data-testid="stFileUploaderDropzone"] { background: #FFFFFF; border: 2px dashed #7C5CC4; border-radius: 14px; padding: .7rem; }
.file { background: #FFFFFF; border-left: 4px solid #7C5CC4; border-radius: 10px; padding: .4rem .65rem;
  font-size: .86rem; font-weight: 700; word-break: break-word; }
.file small { display: block; font-weight: 500; }

.stButton button { background: #FFFFFF; border: 1px solid #E4DCFF; border-radius: 12px; color: #2E2A4F; }
.stButton button p { font-weight: 700; font-size: .9rem; }
.stButton button:hover { border-color: #7C5CC4; color: #7C5CC4; transform: translateY(-1px); }
.stButton button[kind="primary"] { background: linear-gradient(90deg, #E4DCFF, #FBE0EF, #FFE8D6); border: 1px solid #7C5CC4; }
.stButton button[kind="primary"]:hover { color: #2E2A4F; }

[data-testid="stChatMessage"] { background: #FFFFFF; border: 1px solid #E4DCFF; border-radius: 16px; padding: .65rem .85rem; }
[data-testid="stExpander"] details { background: #FAF9F6; border: 1px solid #E4DCFF; border-radius: 12px; }
[data-testid="stChatInput"] > div { border: 2px solid #7C5CC4; border-radius: 16px; background: #FFFFFF; }
.stTabs [data-baseweb="tab"] p { font-weight: 700; font-size: .9rem; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.hero { margin-bottom: .5rem; }
.stApp h4 { font-size: 1.12rem; padding: .3rem 0 0; }
.stats { margin-bottom: .3rem; }
</style>
""".replace("__FONT__", FONT)
