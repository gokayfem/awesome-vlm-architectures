const el=id=>document.getElementById(id)
let timer
async function clip(value){
 try{await navigator.clipboard.writeText(value);el('notice').textContent='Copied';clearTimeout(timer);timer=setTimeout(()=>el('notice').textContent='',1700)}
 catch{prompt('Copy this text',value)}
}
document.querySelectorAll('[data-copy]').forEach(b=>b.onclick=()=>clip(b.dataset.copy))
if(el('share'))el('share').onclick=()=>clip(window.shareURL?.()||location.href)
const menu=document.querySelector('header details')
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&menu.open){menu.open=false;menu.querySelector('summary').focus()}})
document.addEventListener('click',e=>{if(!menu.contains(e.target))menu.open=false})
if(el('query')){
 const query=el('query'),group=el('group'),url=new URL(location.href)
 const items=Array.from(document.querySelectorAll('.tile'),a=>[a,(a.textContent+' '+a.dataset.terms).toLowerCase()])
 query.value=url.searchParams.get('q')||''
 group.value=url.searchParams.get('group')||''
 if(!group.value) group.selectedIndex=0
 let limit=history.state?.limit||24
 function update(reset){
  if(reset)limit=24
  const terms=query.value.trim().toLowerCase().split(/\s+/)
  let count=0
  for(const [a,t] of items)a.hidden=!((!group.value||a.dataset.cat===group.value)&&terms.every(w=>t.includes(w))&&++count<=limit)
  el('count').textContent=count
  el('more').hidden=count<=limit
  el('empty').hidden=count>0
  for(const [k,v] of [['q',query.value],['group',group.value]])v?url.searchParams.set(k,v):url.searchParams.delete(k)
  url.hash=location.hash;history.replaceState({limit},'',url)
 }
 query.oninput=group.onchange=()=>update(true)
 el('more').onclick=()=>{limit+=24;update(false);document.querySelectorAll('.tile:not([hidden])')[limit-24]?.focus({preventScroll:true})}
 el('empty').onclick=()=>{group.value=query.value='';update(true);query.focus()}
 update(false)
}
