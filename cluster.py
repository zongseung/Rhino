#!/usr/bin/python3
"""EXO 1.0.71 • Cascade 3 • B → A → C"""
import json,sys,time,urllib.request as http,urllib.error
BASE='http://127.0.0.1:52425'
MODEL='mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit'
import os,subprocess,re
ROOT=os.path.realpath(os.path.join(os.path.dirname(__file__),'.'))
SSH_CONFIG=os.environ.get('NEMOTRON_SSH_CONFIG', os.path.join(ROOT,'ssh.conf'))
def links():
    import ipaddress
    with open(SSH_CONFIG) as f:cfg=f.read()
    raw = [re.search(' '+key+' ([0-9.]+)',cfg.split('Host '+h+chr(10),1)[1])[1] for h,key in [('B','HostName'),('B','BindAddress'),('C','HostName'),('C','BindAddress')]]
    if len(set(raw))!=4:raise ValueError('Expected four distinct link IPs')
    return [str(ipaddress.IPv4Address(addr)) for addr in raw]
B_IP,AB_IP,C_IP,AC_IP=links()
def req(path,data=None,timeout=60):
    body=json.dumps(data).encode() if data is not None else None
    r=http.Request(BASE+path,body,{'Content-Type':'application/json'})
    try:
        return http.urlopen(r,timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode()[:1200]) from e
def api(path,data=None):
    with req(path,data) as r:return json.load(r)
def bridge(port):
    import socket,subprocess,threading,os
    root=os.path.realpath(os.path.join(os.path.dirname(__file__),'.'))
    def launch(host,*flags):
        return subprocess.Popen(['ssh','-F',SSH_CONFIG,'-NT','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=20',*flags,host],stdin=subprocess.DEVNULL)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',port+2))
        listener.listen(1)
        listener.settimeout(120)
        viaB=launch('B','-R',f'127.0.0.1:{port+1}:127.0.0.1:{port}')
        viaC=launch('C','-R',f'127.0.0.1:{port+1}:127.0.0.1:{port+2}')
        try:
            time.sleep(1)
            if viaB.poll()!=None or viaC.poll()!=None:raise RuntimeError('SSH 연결 실패')
            print('Thunderbolt 준비',port,flush=True)
            c,_=listener.accept()
            time.sleep(.4)
            for attempt in range(70):
                try:
                    b=socket.create_connection((B_IP,port),timeout=2,source_address=(AB_IP,0))
                    break
                except OSError:time.sleep(.2)
            else:raise RuntimeError('Mac B 연결 실패')
            print('링 연결 완료',port,flush=True)
            for x in (b,c):
                x.settimeout(None)
                x.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                # A link that drops silently ends the ring after about 80 s, not never.
                x.setsockopt(socket.SOL_SOCKET,socket.SO_KEEPALIVE,1)
                x.setsockopt(socket.IPPROTO_TCP,0x10,20) # TCP_KEEPALIVE, unnamed before Python 3.10
                x.setsockopt(socket.IPPROTO_TCP,socket.TCP_KEEPINTVL,10)
                x.setsockopt(socket.IPPROTO_TCP,socket.TCP_KEEPCNT,6)
            def pump(src,dst):
                try:
                    while True:
                        data=src.recv(262144)
                        if not data:break
                        dst.sendall(data)
                except OSError as e:print('링 연결 끊김',port,e,flush=True)
                finally:
                    for x in (src,dst):
                        try:x.shutdown(socket.SHUT_RDWR)
                        except OSError:pass
            t=threading.Thread(target=pump,args=(b,c),daemon=True)
            t.start()
            pump(c,b)
        finally:
            viaC.terminate()
            viaB.terminate()

def layout(state):
    import uuid,socket
    def ident():return str(uuid.uuid4())
    nets={k:{i['name']:i['ipAddress'] for i in v['interfaces'] if ':' not in i['ipAddress']} for k,v in state['nodeNetwork'].items()}
    def link(ip):
        matches=[k for k,v in nets.items() if ip in v.values() and k in state['nodeMemory']]
        if len(matches)!=1:raise RuntimeError('세 Mac의 Thunderbolt 주소를 다시 확인하세요.')
        return matches[0]
    b,a,c=map(link,[B_IP,AB_IP,C_IP])
    if link(AC_IP)!=a:raise RuntimeError('Both local addresses must belong to A')
    order=[b,a,c]
    ip=[[ '0.0.0.0',AB_IP,C_IP ],
        [B_IP,'0.0.0.0',C_IP],
        [AC_IP,AC_IP,'0.0.0.0']]
    with socket.socket() as sock:
        sock.bind((AC_IP,0))
        port=sock.getsockname()[1]
        if port>65530:return layout(state)
    hosts={k:[dict(ip=address,port=port) for address in ip[i]] for i,k in enumerate(order)}
    for node,rank in [(b,1),(c,0)]:
        hosts[node][rank]={'ip':'127.0.0.1','port':port+1}
    runners={k:ident() for k in order}
    # Allow a more even allocation once macOS has released wired memory.
    free=[state['nodeMemory'][n]['ramAvailable']['inBytes']/2**30 for n in order]
    cuts=[0,12,24,52]
    if free[0]>7 and free[2]>8:
        cuts=[0,19,33,52] if free[1]>5.7 else [0,19,31,52]
    shards={}
    for i,k in enumerate(order):
        cards=[x['DownloadCompleted']['shardMetadata']['PipelineShardMetadata'] for x in state['downloads'][k] if 'DownloadCompleted' in x and MODEL in str(x)]
        if len(cards)!=1:raise RuntimeError('모델 인식 대기 중입니다.')
        d=cards[0].copy()
        assert d['modelCard']['modelId']==MODEL and d['modelCard']['contextLength']==1048576 and d['nLayers']==52
        d.update(deviceRank=i,worldSize=3,startLayer=cuts[i],endLayer=cuts[i+1])
        shards[runners[k]]={'PipelineShardMetadata':d}
    print(f'EXO • Cascade 3 4bit • B {cuts[1]} → A {cuts[2]-cuts[1]} → C {52-cuts[2]}층',flush=True)
    return {'MlxRingInstance':dict(instanceId=ident(),shardAssignments=dict(modelId=MODEL,runnerToShard=shards,nodeToRunner=runners),hostsByNode=hosts,ephemeralPort=port)}
def cluster():
    import subprocess,os,re
    root=os.path.realpath(os.path.join(os.path.dirname(__file__),'.'))
    try:
        state=api('/state')
    except urllib.error.URLError:
        print('전용 EXO를 시작합니다.',flush=True)
        subprocess.run([sys.executable,'run_native.py','A'],cwd=root,check=True)
        for _ in range(25):
            time.sleep(1)
            try:
                state=api('/state')
                if state.get('nodeNetwork'):break
            except urllib.error.URLError:pass
        else:raise RuntimeError('Mac A에서 EXO가 시작되지 않았습니다. native.log를 확인하세요.')
    def addresses(s):
        return {x['ipAddress']:k for k,v in s['nodeNetwork'].items() for x in v['interfaces'] if x['ipAddress'] in (B_IP, AB_IP, C_IP, AC_IP)}
    global B_IP,AB_IP,C_IP,AC_IP
    B_IP,AB_IP,C_IP,AC_IP=links()
    known=addresses(state)
    master=known.get(AB_IP)
    if not master or not re.fullmatch('[A-Za-z0-9]+',master):
        raise RuntimeError('Mac A의 Thunderbolt 연결 주소가 바뀌었습니다.')
    for h,ip in [('B',B_IP),('C',C_IP)]:
        if ip not in known or known[ip] not in state['nodeMemory']:
            print('Mac '+h+'에 연결합니다.',flush=True)
            # All nodes must be prepared from the same source before launch.
            cmd = 'cd Nemotron-agent && python3 run_native.py '+h+' '+master+' '+(AB_IP if h=='B' else AC_IP)
            subprocess.run(['ssh','-F',SSH_CONFIG,h,cmd],check=True)
    for _ in range(100):
        if len(state.get('nodeMemory',{}))==3 and (state['instances'] or sum(any('DownloadCompleted' in x and MODEL in str(x) for x in v) for v in state['downloads'].values())==3):return state
        time.sleep(1)
        state=api('/state')
    raise RuntimeError('세 Mac의 연결이나 모델 준비가 완료되지 않았습니다. 각 Mac의 native.log를 확인하세요.')

def ready(preview=False):
    state=api('/state') if preview else cluster()
    if not state['instances'] or preview:
        plan=layout(state)
        if preview:
            print('Layout check passed.');return
        import subprocess,os
        logpath=os.path.join(os.path.dirname(os.path.realpath(__file__)),'bridge.log')
        with open(logpath,'ab') as f:
            child=subprocess.Popen([sys.executable,os.path.realpath(__file__),'--relay',str(plan['MlxRingInstance']['ephemeralPort'])],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        time.sleep(1.5)
        if child.poll() is not None:raise RuntimeError('Thunderbolt 연결을 준비할 수 없습니다. bridge.log를 확인하세요.')
        api('/instance',dict(instance=plan))
    prev=None
    for i in range(180):
        state=api('/state')
        for value in state['instances'].values():
            sa=next(iter(value.values()))['shardAssignments']
            if sa['modelId']!=MODEL:raise RuntimeError('다른 모델이 실행 중입니다. 기존 인스턴스를 유지합니다.')
            if len(sa['nodeToRunner'])!=3:raise RuntimeError('현재 인스턴스가 세 대 구성이 아닙니다.')
            data=[state['runners'].get(k,{'Waiting':{}}) for k in sa['runnerToShard']]
            statuses=[next(iter(x)) for x in data]
            if prev!=statuses:print(' · '.join(statuses),flush=True);prev=statuses
            if 'RunnerFailed' in statuses:raise RuntimeError(str(data)[:1300])
            if all(s in ('RunnerReady','RunnerRunning') for s in statuses):return
        if prev and not state['instances']:raise RuntimeError('EXO가 인스턴스를 종료했습니다.')
        time.sleep(1)
    raise RuntimeError('EXO 준비 시간이 초과됐습니다.')
def chat(messages,limit=512,thinking=False):
    data=dict(model=MODEL,messages=messages,temperature=1.0 if thinking else 0.0,top_p=0.95 if thinking else 1,max_tokens=limit,stream=True,stream_options={'include_usage':True},enable_thinking=thinking)
    start=time.monotonic()
    answer='';first=None;usage={};stop=None
    with req('/v1/chat/completions',data,300) as r:
        for line in r:
            if not line.startswith(b'data:'):continue
            chunk=line[5:].strip()
            if chunk==b'[DONE]':break
            obj=json.loads(chunk)
            if obj.get('error'):raise RuntimeError(obj['error'])
            usage=obj.get('usage') or usage
            for c in obj.get('choices',[]):
                stop=c.get('finish_reason') or stop
                s=c.get('delta',{}).get('content')
                if s:
                    if first is None:first=time.monotonic()-start
                    answer+=s
                    print(s,end='',flush=True)
    elapsed=time.monotonic()-start
    print()
    if first is None:raise RuntimeError('표시할 답변이 없습니다. 생성 한도 또는 추론 설정을 확인하세요.')
    print('첫 글자 %.2f초 · 전체 %.2f초 · 생성 %s토큰'%(first,elapsed,usage.get('completion_tokens','?')),flush=True)
    return answer,dict(first=first,total=elapsed,usage=usage,finish=stop)
def main():
    import fcntl
    with open(ROOT+'/launch.lock','a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        ready('--preview' in sys.argv)
    if '--preview' in sys.argv or '--start' in sys.argv:return
    history=[]
    print('짧은 답변 모드입니다. /new 새 대화 · /quit 종료')
    while True:
        q=input('나 > ').strip()
        if not q:continue
        if q=='/quit':break
        if q=='/new':history=[];continue
        history.append({'role':'user','content':q})
        answer,_=chat(history)
        history.append({'role':'assistant','content':answer})
if __name__=='__main__':
    if '--relay' in sys.argv:bridge(int(sys.argv[-1]));sys.exit()
    try:main()
    except (KeyboardInterrupt,EOFError):pass
    except subprocess.CalledProcessError:
        print('연결에 실패했습니다. 두 Mac의 로그인 상태와 Thunderbolt 연결을 확인하세요.')
        sys.exit(1)
    except Exception as e:print('실행 오류',e);sys.exit(1)
