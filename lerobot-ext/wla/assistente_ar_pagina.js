/* 13/11/2026 — script injetado na CÓPIA da página do Vuer usada pelo assistente_ar.py / narrador_ar.py
   (a página do teleop fica intacta). Câmera + microfone do óculos -> servidor -> voz no óculos. */

        (function(){let n=null;const a=new Audio();
        const libera=()=>{a.muted=true;a.play().catch(()=>{});a.muted=false;};
        ['pointerdown','click','touchstart','keydown'].forEach(e=>addEventListener(e,libera,{once:true,capture:true}));
        /* 13/11 narrador/assistente AR (wla/assistente_ar.py, SEM robô): câmera + microfone do óculos num ÚNICO pedido
           (o Quest não libera dois getUserMedia ao mesmo tempo) -> quadros e trechos de fala -> voz aqui no óculos */
        fetch('/narrador_ar/ativo').then(r=>r.ok?r.json():null).then(cfg=>{if(!cfg)return;
         const v=document.createElement('video');v.muted=true;v.playsInline=true;v.autoplay=true;
         v.style.cssText='position:absolute;left:-10px;top:-10px;width:2px;height:2px;opacity:0';document.body.appendChild(v);
         let fluxo=null,rec=null,fila=Promise.resolve(),sessao=null,n_ped=0;
         /* 13/11 GRAVAÇÃO: o servidor diz gravar=true/false em toda resposta; vídeo+áudio em pedaços de 1 s, enviados EM ORDEM */
         const sync=r=>{if(!r)return;
          if(r.gravar&&!rec&&fluxo){sessao=r.sessao;n_ped=0;
           const tipos=['video/webm;codecs=vp9,opus','video/webm;codecs=vp8,opus','video/webm'];
           const mime=tipos.find(t=>window.MediaRecorder&&MediaRecorder.isTypeSupported(t))||'';
           try{rec=new MediaRecorder(fluxo,{mimeType:mime,videoBitsPerSecond:2500000});}catch(e){fetch('/narrador_ar/erro',{method:'POST',body:'gravação: '+e});return;}
           const s0=sessao;
           rec.ondataavailable=ev=>{if(!ev.data||!ev.data.size)return;const i=n_ped++;
            fila=fila.then(()=>fetch(`/narrador_ar/video?sessao=${s0}&i=${i}&dur=1`,{method:'POST',body:ev.data})).catch(()=>{});};
           rec.onstop=()=>{fila=fila.then(()=>fetch(`/narrador_ar/video?sessao=${s0}&fim=1`,{method:'POST',body:''})).catch(()=>{});};
           rec.start(1000);}
          else if(!r.gravar&&rec){try{rec.stop();}catch(e){}rec=null;}};
         const toca=w=>{if(w){a.src=w;a.play().catch(()=>{});}};
         let t_fim_fala=0;a.addEventListener('ended',()=>{t_fim_fala=Date.now()});
         let camOk=false,ctx=null,trilha=null,maxr=0,lim0=0,estado_mic='pedindo permissão',zeros=0,pedindo=false;
         const diag=()=>({ouvido:'ouvindo',mic:estado_mic,audio:ctx?ctx.state:'sem',nivel:+maxr.toFixed(4),limiar:+lim0.toFixed(4),
           camera:camOk,fps:(fluxo&&fluxo.getVideoTracks()[0]?fluxo.getVideoTracks()[0].getSettings().frameRate:null),trilha:trilha?(trilha.label+' muted='+trilha.muted+' '+trilha.readyState):'nenhuma'});
         setInterval(()=>{fetch('/narrador_ar/estado',{method:'POST',body:JSON.stringify(diag())}).then(r=>r.json()).then(sync).catch(()=>{});
           if(cfg.ouvir&&trilha&&trilha.readyState==='ended')abreMic(false);maxr=0;},5000);
         const wav=(x,sr)=>{const b=new ArrayBuffer(44+x.length*2),dv=new DataView(b);const W=(o,t)=>{for(let i=0;i<t.length;i++)dv.setUint8(o+i,t.charCodeAt(i))};
          W(0,'RIFF');dv.setUint32(4,36+x.length*2,true);W(8,'WAVEfmt ');dv.setUint32(16,16,true);dv.setUint16(20,1,true);dv.setUint16(22,1,true);
          dv.setUint32(24,sr,true);dv.setUint32(28,sr*2,true);dv.setUint16(32,2,true);dv.setUint16(34,16,true);W(36,'data');dv.setUint32(40,x.length*2,true);
          for(let i=0;i<x.length;i++)dv.setInt16(44+i*2,Math.max(-1,Math.min(1,x[i]))*32767,true);return new Blob([b],{type:'audio/wav'})};
         const escuta=st=>{                      /* detector de fala por energia sobre a trilha de áudio */
          const at=st.getAudioTracks()[0];if(!at){estado_mic='sem trilha de áudio';return;}
          trilha=at;estado_mic='liberado';if(ctx)ctx.close();ctx=new AudioContext();ctx.resume();
          const src=ctx.createMediaStreamSource(new MediaStream([at])),pr=ctx.createScriptProcessor(4096,1,1);
          src.connect(pr);pr.connect(ctx.destination);
          let nf=0.01,falando=false,bufs=[],antes=[],sil=0,dur=0;const bl=4096/ctx.sampleRate;
          pr.onaudioprocess=e=>{const x=new Float32Array(e.inputBuffer.getChannelData(0));e.outputBuffer.getChannelData(0).fill(0);
           let r=0;for(let i=0;i<x.length;i++)r+=x[i]*x[i];r=Math.sqrt(r/x.length);maxr=Math.max(maxr,r);
           const surdo=!a.paused||Date.now()-t_fim_fala<700;const lim=Math.max(nf*3,0.012);lim0=lim;
           if(surdo){falando=false;bufs=[];antes=[];return;}
           if(!falando){nf=0.97*nf+0.03*Math.min(r,0.05);antes.push(x);if(antes.length>3)antes.shift();
            if(r>lim){falando=true;bufs=antes.slice();antes=[];sil=0;dur=0;}return;}
           bufs.push(x);dur+=bl;sil=r<lim?sil+bl:0;
           if(sil>0.9||dur>12){falando=false;if(dur-sil<0.4){bufs=[];return;}
            const n=bufs.reduce((t,b)=>t+b.length,0),y=new Float32Array(n);let o=0;for(const b of bufs){y.set(b,o);o+=b.length}bufs=[];
            const k=ctx.sampleRate/16000,z=new Float32Array(Math.floor(n/k));for(let i=0;i<z.length;i++)z[i]=y[Math.floor(i*k)];
            fetch('/narrador_ar/ouvi',{method:'POST',body:wav(z,16000)}).then(r=>r.json()).then(r=>{toca(r.wav);sync(r);}).catch(()=>{});}};};
         const abreMic=async simples=>{if(pedindo)return;pedindo=true;zeros=0;   /* microfone mudo: reabre só o áudio, sem filtros */
          try{const st=await navigator.mediaDevices.getUserMedia({audio:simples?true:{echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
           escuta(st);estado_mic='reaberto'+(simples?' (sem filtros)':'');}catch(e){estado_mic='erro ao reabrir: '+e;}pedindo=false;};
         const abre=async()=>{if(ctx&&ctx.state!=='running')ctx.resume();if(camOk||pedindo)return;pedindo=true;
          try{const st=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment',width:1280,height:960,frameRate:{ideal:30,min:24}},
              audio:cfg.ouvir?{echoCancellation:true,noiseSuppression:true,autoGainControl:true}:false});
           fluxo=st;v.srcObject=new MediaStream(st.getVideoTracks());await v.play();camOk=true;if(cfg.ouvir)escuta(st);
          }catch(e){estado_mic='erro: '+e;fetch('/narrador_ar/erro',{method:'POST',body:'câmera/microfone: '+e});}pedindo=false;};
         abre();['pointerdown','click','touchstart','keydown'].forEach(ev=>addEventListener(ev,abre,{capture:true}));
         const c=document.createElement('canvas');
         (async function laco(){for(;;){const t0=Date.now();
          if(camOk&&v.videoWidth&&a.paused){try{c.width=640;c.height=Math.round(640*v.videoHeight/v.videoWidth);
           c.getContext('2d').drawImage(v,0,0,c.width,c.height);const jpg=await new Promise(r=>c.toBlob(r,'image/jpeg',.85));
           const r=await (await fetch('/narrador_ar/quadro',{method:'POST',body:jpg})).json();toca(r.wav);sync(r);}catch(e){}}
          await new Promise(r=>setTimeout(r,Math.max(200,cfg.intervalo*1000-(Date.now()-t0))));}})();});
        })();
        