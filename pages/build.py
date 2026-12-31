from layout import *
import math

# Illustration of image patches for the ViT feature.
im=Image.new('RGB',(1420,1040),'#272b46')
d=ImageDraw.Draw(im)
for x in range(10,1420,32):
    for y in range(10,1040,32):d.ellipse((x,y,x+2,y+2),fill='#484c64')
def tile(x,y,z):
    return 710+59*(x-y),390+30*(x+y-8)+z
for layer in [2,1,0]:
    for i in range(8):
        for j in range(8):
            z=layer*103
            a,b,c,e=[tile(x,y,z) for x,y in [(i,j),(i+.93,j),(i+.93,j+.93),(i,j+.93)]]
            color=('#343955' if layer==2 else '#6373b7') if layer else ['#b9c6ff','#dde1ff','#8196eb','#f6a581'][int(1.65+1.62*math.sin(i*.67+j*.84))]
            for start,end,shade in [(e,c,'#576299'),(c,b,'#444f80')]:
                d.polygon([start,end,(end[0],end[1]+12),(start[0],start[1]+12)],fill=shade)
            d.polygon([a,b,c,e],fill=color,outline='#99a8ea',width=2)
art=poster('patches',im)
readme=Path('README.md').read_text()
rows=re.findall(r'^\| (\d{4}[^|]*)\| ([^|]+) \| (.*) \|$',readme,re.M)
sections=readme.split('\n### ')[1:]
assert len(rows)==len(sections)>0
def plain(s):
    s=re.sub(r'\[([^]]+)\]\([^)]+\)',r'\1',s)
    return html.unescape(re.sub('<[^>]*>','',s).replace('**','').replace('`','')).strip()
notice=blob+'assets/architectures/FIGURE_NOTICE.md'
for (date,title,subtitle),section in zip(rows,sections):
    header=section.splitlines()[0]
    assert title in header
    key='model-'+re.search(r'architecture-figure:(\d+)',section)[1]
    slug=re.sub(r'[^\w -]','',header.lower()).replace(' ','-')
    links=re.findall(r'\[!\[([^]]+)\]\([^)]+\)\]\((https://[^)]+)\)',section)
    assert links,title
    actions=''.join(link(l+' ↗',u,i==0) for i,(l,u) in enumerate(dict.fromkeys(links)))
    body=f'<p>Release date · {E(date.strip())} &nbsp; <a href="{gh}#{slug}">Repository entry ↗</a></p>'
    abstract=plain(section.split('\n\n')[1])
    if len(abstract)>1100:abstract=abstract[:1100].rsplit(' ',1)[0]+'…'
    body+='<p>'+E(abstract)+'</p>'
    figure=section.split('<!-- architecture-figure:')[1].split('<!-- /architecture-figure')[0]
    src=re.search(r'<img src="([^"]+)" alt="([^"]*)"',figure)
    pic=art
    if src:
        path,alt=src.groups()
        assert Path(path).is_file()
        caption=re.search(r'<sub>(.*?)</sub>',figure,re.S)[1]
        caption=re.sub(r'<a href="([^"]+)">(.*?)</a>',lambda m:'<a href="'+E(m[1] if m[1].startswith('https://') else blob+m[1])+'">'+E(m[2])+'</a>',caption)
        pic=poster(key,path,1600)
        body+=f'<figure><a href="{blob+path}"><img src="{pic}" alt="{E(html.unescape(alt))}"></a><figcaption>{caption}</figcaption></figure>'
    else:
        note=plain(figure.split('-->',1)[-1].strip().lstrip('> '))
        body+='<p>'+E(note)+'</p>'
    notes=section.partition('</summary>')[2].partition('</details>')[0].strip()
    paragraphs=[plain(s) for s in notes.split('\n\n') if plain(s)]
    if paragraphs:body+='<h2>Research notes</h2>'+''.join('<p>'+E(s)+'</p>' for s in paragraphs)
    body+='<p><a href="'+notice+'">Figure attribution and rights ↗</a></p>'
    detail(key,title,date[:4],plain(subtitle),pic,body,actions,keywords=abstract[:280],thumb=art if title=='ViT' else None)
home(f'Find primary sources, architecture diagrams and research notes for {len(rows)} vision and multimodal models. Search by name, technique or release year.','Models','model-155',
     link('Browse models ↓','#browse',True)+link('Cite the collection ↗',gh+'#citation'),
     before='<p>Read the <a href="https://github.com/gokayfem/awesome-vlm-architectures/blob/main/RELATED-RESEARCH.md">guide to spatial decisions, video memory and model adaptation</a>.</p><p>Looking for a workflow? Explore <a href="https://gokayfem.github.io/ComfyUI_VLM_nodes/">ComfyUI VLM Nodes</a>.</p>',compact=True)
