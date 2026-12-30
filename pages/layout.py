import html, json, re, shutil
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont

projects = {
 'shader-skills': ('Shader Skills','Interactive graphics','#c6f36d'),
 'glsl-studies': ('GLSL Studies','Procedural graphics','#ffba79'),
 'image-to-sculpt': ('Image to Sculpt','3D reconstruction','#ffad93'),
 'awesome-vlm-architectures': ('VLM Architectures','Research library','#acbaff'),
 'ComfyUI_VLM_nodes': ('ComfyUI VLM Nodes','Vision workflows','#80e1c9'),
}
repo = Path.cwd().name
name, subject, accent = projects[repo]
base = f'https://gokayfem.github.io/{repo}/'
gh = f'https://github.com/gokayfem/{repo}'
blob = gh+'/blob/main/'
out = Path('_site')
out.mkdir(exist_ok=True)
for file in Path('pages').glob('*'):
    if file.suffix in ('.css','.js','.svg'): shutil.copy(file,out/file.name)
for file in ['LICENSE','THIRD_PARTY_NOTICES.md','CREDITS.md','credit.md']:
    if Path(file).exists(): shutil.copy(file,out/file)
E = html.escape
urls, cards = [], []
menu = ''.join(f'<a href="https://gokayfem.github.io/{key}/">{info[0]} ↗</a>' for key,info in projects.items())
logo='<svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">'+''.join(f'<ellipse cx="16" cy="16" rx="15" ry="6" stroke="currentColor" stroke-width="1.45" transform="rotate({i} 16 16)"/>' for i in range(0,180,30))+'</svg>'
(out/'icon.svg').write_text(logo.replace('<svg ','<svg xmlns="http://www.w3.org/2000/svg" style="color:#376b75" '))
def link(label,href,primary=False,attr=''):
    return f'<a class="btn {"primary" if primary else ""}" href="{E(href)}" {attr}>{E(label)}</a>'
def copy(label,s):
    return f'<button data-copy="{E(s)}">{E(label)}</button>'
def install():
    command=f'npx skills add gokayfem/{repo}'
    return f'<div class="command"><code>{command}</code>{copy("Copy",command)}</div>'
def poster(key,source,wide=920):
    im=source.copy() if isinstance(source,Image.Image) else Image.open(source)
    im.thumbnail((wide,wide))
    im.convert('RGB').save(out/(key+'.jpg'),quality=88,optimize=True)
    return key+'.jpg'
def font(size):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/System/Library/Fonts/Supplemental/Arial.ttf'):
        if Path(f).exists():return ImageFont.truetype(f,size)
    return ImageFont.load_default(size=size)
def social(pic):
    card=Image.new('RGB',(1200,630),'#142124')
    card.paste(ImageOps.fit(Image.open(out/pic),(600,630)),(600,0))
    d=ImageDraw.Draw(card);d.text((52,54),subject.upper(),fill=accent,font=font(22))
    for i,w in enumerate(name.split()):
        d.text((48,184+i*74),w,font=font(64),fill='white')
    d.text((52,546),'Gökay Aydoğan   /   @gokayfem',font=font(24),fill='white')
    card.save(out/'social.jpg',quality=90)
def page(key,title,description,pic,body,script=''):
    assert re.fullmatch('[a-zA-Z0-9_-]+',key) and key not in urls
    urls.append(key)
    url=base+('' if key=='index' else key+'.html')
    title=E(title+(' · '+name if key!='index' else '')+' · Gökay Aydoğan')
    desc=E(description[:300])
    (out/(key+'.html')).write_text(f'''<!doctype html>
<html lang="en" style="--accent:{accent}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><meta name="description" content="{desc}"><link rel="canonical" href="{url}">
<meta property="og:title" content="{title}"><meta property="og:description" content="{desc}"><meta property="og:url" content="{url}"><meta property="og:type" content="website">
<meta property="og:image" content="{base+pic}"><meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="icon.svg"><link rel="stylesheet" href="style.css"><script src="site.js" defer></script></head>
<body><a class="skip" href="#main">Skip to content</a>
<header><a href="https://github.com/gokayfem" class="brand">{logo}Gökay Aydoğan</a><details><summary>Projects</summary><nav>{menu}</nav></details><a href="{gh}">GitHub ↗</a></header>
<main id="main">{body}</main>
<footer><a href="./">{name}</a><a href="{gh}/issues">Feedback ↗</a><a href="https://github.com/gokayfem">@gokayfem ↗</a></footer>
<output id="notice" role="status"></output>{script}</body></html>''')
def detail(key,title,category,desc,pic,body,actions='',script='',keywords='',thumb=None):
    cards.append((key,title,category,desc,thumb or pic,keywords))
    page(key,title,desc,pic,f'''<article><a class="back" href="./#browse">← {name}</a>
    <div class="label">{E(category)}</div><h1>{E(title)}</h1><p class="lead">{E(desc)}</p>
    <div class="actions">{actions}<button id="share">Copy link</button></div>{body}</article>''',script)
def home(desc,section,feature,actions='',extra='',before='',compact=False):
    key,title,_,_,pic,_=next(c for c in cards if c[0]==feature)
    social(pic)
    tiles=''.join(f'''<a class="tile" data-cat="{E(cat)}" data-terms="{E(key+" "+kw+" "+d)}" href="{key}.html">
    {'' if compact else f'<img src="{img}" alt="" loading="lazy">'}
    <div><div class="label">{E(cat)} <span>↗</span></div><h3>{E(t)}</h3>{f"<p>{E(d)}</p>" if compact else ""}</div></a>''' for key,t,cat,d,img,kw in cards)
    cats=sorted({c[2] for c in cards})
    options=''.join(f'<option>{E(c)}</option>' for c in cats)
    filters=f'''<div class="filters"><input type="search" id="query" aria-label="Search entries" placeholder="Search {section.lower()}…">
    <select id="group" aria-label="Filter entries"><option value="">All categories</option>{options}</select></div>''' if len(cards)>5 else ''
    page('index',name,desc,'social.jpg',f'''<section class="hero"><div class="intro"><div class="label"><i></i>{subject}</div>
    <h1>{name}</h1><p>{E(desc)}</p><div class="actions">{actions or link("Explore ↓","#browse",True)}</div>{extra}</div>
    <a class="feature" href="{feature}.html"><img src="{pic}" alt="" fetchpriority="high"><div><b>{E(title)}</b><span>↗</span></div></a></section>
    {before}<section id="browse"><div class="bar"><h2>{section} <small id="count" aria-live="polite">{len(cards)}</small></h2>{filters}</div>
    <div id="grid" class="{'compact' if compact else ''}">{tiles}</div><div class="more"><button hidden id="more">Show more</button><button hidden id="empty">No results · Reset filters</button></div></section>''')
    entries=''.join(f'<url><loc>{base}{k+".html" if k!="index" else ""}</loc></url>' for k in urls)
    (out/'sitemap.xml').write_text(f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</urlset>')
    print(f'Built {len(urls)} pages')
