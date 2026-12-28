import json,sys,os
folder,pre=sys.argv[1],sys.argv[2]
def get(name,split):
    p=os.path.join(folder,name+'_'+split+'.json')
    if not os.path.exists(p): return None,None
    r=list(json.load(open(p))[split].values())[0]['guarded']
    fr={}
    for k,v in r['per_case'].items(): fr.setdefault(k.split('@')[0],[]).append(v['mean_nmse'])
    return r['ensemble']['mean_nmse'],' '.join('%s %.3f'%(k,sum(v)/len(v)) for k,v in sorted(fr.items()))
A,fa=get(pre,'lowfreq_a30'); B,fb=get(pre+'_seeds','lowfreq_a30'); C,fc=get(pre+'_a25','lowfreq_a25'); D,fd=get(pre+'_a25_seeds','lowfreq_a25')
for n,x,f in (('A',A,fa),('B',B,fb),('C',C,fc),('D',D,fd)): print(n,'MISSING' if x is None else '%.4f   (%s)'%(x,f))
if A is None or B is None: print('VERDICT: WAIT (main test incomplete)'); sys.exit()
main=A<0.1879 and B<0.2343 and (A+B)/2<=0.190
print('two-set mean %.4f'%((A+B)/2))
if not main: print('VERDICT: NO WIN'); sys.exit()
if C is None or D is None: print('VERDICT: WAIT (main test passed, confirmation incomplete)'); sys.exit()
print('VERDICT:','CONFIRMED WIN' if (C<0.0892 and D<0.0792) else 'MAIN-TEST WIN, NOT CONFIRMED')
