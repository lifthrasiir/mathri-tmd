import math
L2=math.log2
# compoundn cells: x-binade ex (|x|~1.5*2^ex), n-octave j (|n|~1.5*2^j), j=0..62; x>0 and x<0, n>0 and n<0 -> factor 4
def cells():
    for ex in range(-120,10):
        for j in range(0,63):
            x=1.5*2.0**ex; n=1.5*2.0**j
            l=abs(math.log1p(x)) if x<1e300 else 0
            Y=n*l
            if Y<2.0**-54 or Y>745: continue
            yield ex,j,Y,x,2.0**52*2.0**j*4
tot=0;col={}
for W in (70,80,90):
    tot=0;c=0;cost=0
    for ex,j,Y,x,p in cells():
        tot+=p
        if 2.0**52*Y*x*math.exp(min(Y,700))<=2.0**-W:
            c+=p
            # linear-segment cost in v-space at tolerance 2^-W: L_v=2^(27-W/2-ex)e^{-Y/2}; #v ~ p
            Lv=2.0**(27-W/2-ex)*math.exp(-Y/2)
            cost+=p/max(Lv,1)
    print("W=T=%d: total pairs 2^%.2f, collapsed 2^%.2f (%.0f%%), v-segments 2^%.1f, hits 2^%.1f"%(W,L2(tot),L2(c),100*c/tot,L2(cost),L2(c)-W+1))
# remaining by n-octave after collapse (W=80)
rem={}
for ex,j,Y,x,p in cells():
    if not 2.0**52*Y*x*math.exp(min(Y,700))<=2.0**-80:
        rem[j]=rem.get(j,0)+p
print("remaining (non-collapsed, W=80) total 2^%.2f"%L2(sum(rem.values())))
print(" by n-octave:", " ".join("%d:%.1f"%(j,L2(v)) for j,v in sorted(rem.items()) if j%8==0))
# rootn: inputs per n-octave and (M,n) pairs
print("rootn |n|>=2^55 inputs 2^%.2f of 2^%.2f"%(L2(2**62*2*(2**63-2**55)),L2(2**62*2*2**63)))
S=0
for k in range(1,187): S+=max(0,2**62.5/k-2**55)
for k in range(1,373): S+=max(0,min(2**63,2**63.5/k)-2**55)
print("rootn (M,n) pairs for |n|>=2^55 (one sign of n): 2^%.2f, #M=%d"%(L2(S),186+372))
seg=0
for k in range(1,187): seg+=max(0,2**62.5/k-2**55)/(2**22/k)
for k in range(1,373): seg+=max(0,min(2**63,2**63.5/k)-2**55)/(2**22/(k/2))
seg*=2
print("rootn per-M n-scan segments (L=2^22/k), both signs of n: 2^%.2f -> %.2f GPU-years at 2^30 seg/20s"%(L2(seg),seg/2**30*20/3.156e7))
