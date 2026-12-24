# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
import sys; sys.path.insert(0,HERE)
from bilge_ref import *
import os
ALPHA=float(os.environ.get('ALPHA','0.7')); SMOOTH=int(os.environ.get('SMOOTH','1'))
get=loader()
calib=["Dün akşam yağmur başladı ve sokaklar kısa sürede göle döndü.","Bu yazılımın lisans koşulları kullanıcı sözleşmesinde ayrıntılı olarak açıklanmıştır.","Futbol maçında ev sahibi takım ikinci yarıda üç gol atarak şampiyonluğu garantiledi.","Doktor hastaya günde iki kez yemeklerden sonra almasını söylediği ilacı yazdı.","Kitapta anlatılan olaylar on dokuzuncu yüzyılın sonunda Anadolu'da geçiyor.","How do I reset my password if I no longer have access to my email address?","The committee approved the budget proposal after a long discussion about infrastructure.","Elektrikli araçların şarj istasyonları şehir merkezlerinde hızla yaygınlaşıyor.","Ödeme işlemi başarısız oldu, lütfen kart bilgilerinizi kontrol edip tekrar deneyin.","Deniz kıyısındaki küçük kasabada her sabah balıkçılar ağlarını topluyordu.","Yönerge: Verilen metni sınıflandırın\nSorgu: Kargom üç gündür şubede bekliyor.","Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: Vergi beyannamesi ne zaman verilir?"," Gelir vergisi beyannamesi her yıl mart ayı boyunca elektronik ortamda verilir.","Şifre sıfırlama bağlantısı e-posta adresinize gönderildi.","Toplantı notları ortak klasöre yüklendi, lütfen inceleyip geri bildirim verin.",
"Türkiye'nin başkenti Ankara'dır ve ülkenin ikinci büyük şehri İstanbul'dur.","Python programlama dilinde liste ve sözlük veri yapıları sık kullanılır.","Güneş sistemindeki en büyük gezegen Jüpiter'dir.","Yapay zeka modelleri büyük veri kümeleri üzerinde eğitilir.","Bu akşam arkadaşlarımla sinemaya gitmeyi düşünüyorum, sen de gelmek ister misin?","The quick brown fox jumps over the lazy dog near the river bank.","Hastaneye gitmeden önce randevu almanız gerekmektedir.","Merkez Bankası faiz kararını açıkladı ve enflasyon beklentileri düştü.","Bu fonksiyon iki sayıyı toplar ve sonucu döndürür.","İstanbul Boğazı Avrupa ile Asya'yı birbirinden ayırır."]
def q8w(W):          # W [out,in] -> int8 [in,out], per-output-channel scale b[out]
    b=np.abs(W).max(1)/127.0; b[b==0]=1; w=np.clip(np.round(W/b[:,None]),-128,127).astype(np.int8).T; return w,b
def qact(h):         # per-token dynamic
    sa=np.maximum(np.abs(h).max(-1,keepdims=True)/127.0,1e-12); return np.clip(np.round(h/sa),-127,127),sa
MODE=os.environ.get('MODE','f'); MARG=float(os.environ.get('MARG','0.5')); TILES={}
CUR=[None]
def qlin(h,w,b,key=None):
    a,sa=qact(h); acc=a@w.astype(np.float32)
    if MODE=='f': return acc*sa*b
    til=32 if key and key[1]=='d' else 128; N=acc.shape[1]; out=np.zeros_like(acc)
    for j in range(0,N,til):
        blk=acc[:,j:j+til]
        if MODE=='rec': m=np.abs(blk).max(); TILES[(key,j)]=max(TILES.get((key,j),0),m); sh=0
        else: m=TILES[(key,j)]; 
        if MODE!='rec':
            sh=int(np.ceil(np.log2(max(m,1)*(1+MARG)/127.0))); sh=max(sh,0)
            out[:,j:j+til]=np.clip(np.floor(blk/2.0**sh+0.5),-128,127)*2.0**sh
        else: out[:,j:j+til]=blk
    return out*sa*b
# --- calibration stats (float model) ---
stats={}
def collect():
    for t in calib:
        ids=encode_ids(t); T=len(ids); x=get('embed_tokens.weight')[ids].copy(); ang=np.outer(np.arange(T),inv_freq()); c,s=np.cos(ang),np.sin(ang)
        for l in range(L):
            p='layers.%d.'%l; st=stats.setdefault(l,{k:np.zeros(n,np.float32) for k,n in (('h1',D),('h2',D),('o',D),('dn',FF))})
            h=rms(x,get(p+'input_layernorm.weight')); st['h1']=np.maximum(st['h1'],np.abs(h).max(0))
            q=(h@get(p+'self_attn.q_proj.weight').T).reshape(T,H,HD); k=(h@get(p+'self_attn.k_proj.weight').T).reshape(T,KVH,HD); v=(h@get(p+'self_attn.v_proj.weight').T).reshape(T,KVH,HD)
            q=rot(q,c,s); k=rot(k,c,s); k=np.repeat(k,H//KVH,1); v=np.repeat(v,H//KVH,1)
            sc=np.einsum('thd,shd->hts',q,k)/8.0; sc=np.exp(sc-sc.max(-1,keepdims=True)); sc/=sc.sum(-1,keepdims=True)
            o=np.einsum('hts,shd->thd',sc,v).reshape(T,D); st['o']=np.maximum(st['o'],np.abs(o).max(0))
            x=x+o@get(p+'self_attn.o_proj.weight').T
            h=rms(x,get(p+'post_attention_layernorm.weight')); st['h2']=np.maximum(st['h2'],np.abs(h).max(0))
            g=h@get(p+'mlp.gate_proj.weight').T; u=h@get(p+'mlp.up_proj.weight').T; a=(g/(1+np.exp(-g)))*u; st['dn']=np.maximum(st['dn'],np.abs(a).max(0))
            x=x+a@get(p+'mlp.down_proj.weight').T
# --- build quantized layers ---
def smooth_scale(amax,Ws,alpha):      # Ws: list of [out,in] weights consuming this activation
    wmax=np.maximum.reduce([np.abs(W).max(0) for W in Ws]); s=np.maximum(amax,1e-5)**alpha/np.maximum(wmax,1e-5)**(1-alpha); return s.astype(np.float32)
Lq=[]
def build():
    for l in range(L):
        p='layers.%d.'%l; st=stats.get(l); g1=get(p+'input_layernorm.weight').copy(); g2=get(p+'post_attention_layernorm.weight').copy()
        Wq,Wk,Wv,Wo=[get(p+'self_attn.%s_proj.weight'%n).copy() for n in 'qkvo']; Wg,Wu,Wd=[get(p+'mlp.%s_proj.weight'%n).copy() for n in ('gate','up','down')]
        if SMOOTH:
            s1=smooth_scale(st['h1'],[Wq,Wk,Wv],ALPHA); g1=g1/s1; Wq*=s1; Wk*=s1; Wv*=s1
            s2=smooth_scale(st['h2'],[Wg,Wu],ALPHA); g2=g2/s2; Wg*=s2; Wu*=s2
            # o-input: fold 1/s into v_proj rows (shared across the 4 q-heads of a kv group -> use group max)
            so=smooth_scale(st['o'],[Wo],ALPHA).reshape(H,HD); sg=so.reshape(KVH,H//KVH,HD).max(1)       # [KVH,HD]
            Wv=(Wv.reshape(KVH,HD,D)/sg[:,:,None]).reshape(KVH*HD,D); sfull=np.repeat(sg,H//KVH,0).reshape(D); Wo=Wo*sfull[None,:]
            sd=smooth_scale(st['dn'],[Wd],ALPHA); Wu=Wu/sd[:,None]; Wd=Wd*sd[None,:]
        Lq.append(dict(g1=g1,g2=g2,qkv=q8w(np.concatenate([Wq,Wk,Wv],0)),o=q8w(Wo),gu=q8w(np.concatenate([Wg,Wu],0)),d=q8w(Wd)))
def forward_q(ids):
    T=len(ids); x=get('embed_tokens.weight')[ids].copy(); ang=np.outer(np.arange(T),inv_freq()); c,s=np.cos(ang),np.sin(ang)
    for l in range(L):
        m=Lq[l]; h=rms(x,m['g1']); qkv=qlin(h,*m['qkv'],key=(l,'qkv'))
        q=qkv[:,:D].reshape(T,H,HD); k=qkv[:,D:D+KVH*HD].reshape(T,KVH,HD); v=qkv[:,D+KVH*HD:].reshape(T,KVH,HD)
        q=rot(q,c,s); k=rot(k,c,s); k=np.repeat(k,H//KVH,1); v=np.repeat(v,H//KVH,1)
        sc=np.einsum('thd,shd->hts',q,k)/8.0; sc=np.exp(sc-sc.max(-1,keepdims=True)); sc/=sc.sum(-1,keepdims=True)
        o=np.einsum('hts,shd->thd',sc,v).reshape(T,D); x=x+qlin(o,*m['o'],key=(l,'o'))
        h=rms(x,m['g2']); gu=qlin(h,*m['gu'],key=(l,'gu')); g,u=gu[:,:FF],gu[:,FF:]; x=x+qlin((g/(1+np.exp(-g)))*u,*m['d'],key=(l,'d'))
    return rms(x,get('norm.weight'))
def embq(text): e=forward_q(encode_ids(text)).mean(0); return e/np.linalg.norm(e)
if __name__=='__main__':
    if SMOOTH: collect()
    build()
    if MODE=='o8':
        pass
        MODE='rec'
        for t in calib: embq(t)
        MODE='o8'
    Q="Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
    qs=["Grip aşısı ne sıklıkla yaptırılmalı?","Yüksek tansiyonu olan biri yaşam tarzında neleri değiştirmeli?"]
    ds=["Mevsimsel grip aşısının her yıl tekrarlanması önerilir, çünkü dolaşımdaki virüs suşları sürekli değişir.","Tetanoz aşısının koruyuculuğu yaklaşık on yıl sürer, bu sürenin sonunda rapel doz yapılması gerekir.","Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli egzersiz yapmaları ve kilo vermeleri önerilir.","Kolesterol düzeyini düşürmek için doymuş yağ alımının sınırlandırılması ve lifli gıdaların artırılması gerekir."]
    texts=[Q+q for q in qs]+[' '+d for d in ds]
    cs=[]
    for t in texts:
        ef=embed(t,get); eq=embq(t); cs.append(float(ef@eq))
    print('SMOOTH',SMOOTH,'ALPHA',ALPHA,'cos(float,int8) per text:',np.round(cs,4))
    qe=np.stack([embq(t) for t in texts[:2]]); de=np.stack([embq(t) for t in texts[2:]]); print(np.round(qe@de.T,4))
