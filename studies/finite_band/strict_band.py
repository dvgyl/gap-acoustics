"""Prove a uniform single-piston gain with exact rational interval arithmetic."""
from fractions import Fraction as F
from math import isqrt, factorial
from arrays import write

class Box:
    def __init__(self,lo,hi=None):
        self.lo=F(lo)
        self.hi=self.lo if hi is None else F(hi)
    def __add__(self,b):
        b=box(b)
        return Box(self.lo+b.lo,self.hi+b.hi)
    __radd__=__add__
    def __neg__(self):
        return Box(-self.hi,-self.lo)
    def __sub__(self,b):
        return self+-box(b)
    def __rsub__(self,b):
        return box(b)+-self
    def __mul__(self,b):
        b=box(b)
        v=[x*y for x in (self.lo,self.hi) for y in (b.lo,b.hi)]
        return Box(min(v),max(v))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=box(b)
        assert b.lo*b.hi>0
        return self*Box(1/b.hi,1/b.lo)
    def __rtruediv__(self,b):
        return box(b)/self
    def absmax(self):
        return max(abs(self.hi),abs(self.lo))
def box(x):
    return x if isinstance(x,Box) else Box(x)

def root_up(x):
    scale=10**12
    return F(1+isqrt(x.numerator*scale**2//x.denominator),scale)

def j0_sign(x):
    # Beyond term 20 the alternating Bessel series decreases in magnitude.
    t=x*x/4
    total=sum((-t)**i/factorial(i)**2 for i in range(21))
    err=t**21/factorial(21)**2
    assert abs(total)>err
    return 1 if total>0 else -1

def main():
    a=F('.015')
    ell=F('.0125')
    pi=Box('3.14159265358979','3.14159265358980')
    c=Box('343.23','343.24')
    height=F('.00013')/(pi*a*a)
    alpha=F('.0000214') # Upper bound on both thermal and momentum diffusivity.
    temperature,gas=F('293.15'),F('287.05')
    assert c.lo**2 < F('1.4')*gas*temperature < c.hi**2
    density=F(101325)/(gas*temperature)
    viscosity2=F('0.000001458')**2*temperature**3/(temperature+F('110.4'))**2
    assert viscosity2 < (alpha*F('.707')*density)**2
    j1,j2=F('2.41'),F('5.53')
    assert [j0_sign(x) for x in (j1,j2)]==[-1,1]
    bounds=[]
    damping=[]
    for f0 in range(600,950):
        f=Box(f0,f0+1)
        k=2*pi*f/c
        ka=k*a
        t=k*ell
        eps=(1-4/j1**2-4/j2**2+8*alpha/(2*pi*f*a*a)).hi
        rr=1/(1-eps)
        kk=1+F('.4')*eps
        g=t.hi**2*rr*kk
        assert g<1
        co=g/(2*(1-g))
        sinc=g/(6*(1-g))
        # z0 = ka^2/2 + i*(8/3pi)*ka. The exponential remainder is bounded
        # by (ka*d)^2/2 for real d. Here d is at most two radii.
        mass=8/(3*pi)
        zr=ka*ka/2
        zi=mass*ka
        ez=2*mass.hi*ka.hi**3
        zmax=mass.hi*ka.hi
        eu=co*zmax+ez+t.hi*((rr-1)+rr*sinc)
        ev=co+t.hi*kk*(1+sinc)*zmax
        assert ev<1
        upr=zr
        upi=zi+t
        umax=root_up(upr.absmax()**2+upi.absmax()**2)
        load_error=(eu+ev*umax)/(1-ev)
        # 1/H = (d + i*k*height*(u/v)/2)/d.
        dreal=1-f*f/1700**2
        dimag=f/17000
        dmin2=dreal.lo**2+dimag.lo**2
        re=dreal-k*height*upi/2
        im=dimag+k*height*upr/2
        value=root_up((re.absmax()**2+im.absmax()**2)/dmin2)
        value+=root_up((k.hi*height.hi*load_error/2)**2/dmin2)
        bounds.append(value)
        # Dissipation in the bore adds to the radiation resistance at its input.
        # The real part of z is at least x^2*(1-4*x^2/6)/2 for x=ka.
        rz=ka.lo**2*(1-4*ka.hi**2/6)/2
        rp=rz/(2*(1+ev)**2)
        abs_port=(umax+eu)/(2*(1-ev))
        xb=(dreal/(k*height)).absmax()
        damping.append(xb*abs_port/rp)
    worst=max(bounds)
    assert worst<F('.742')
    write('strict_band',dict(band_hz=[600,950],num_intervals=len(bounds),
                             inverse_gain_upper_rounded_up=float((worst*10**8).__ceil__()/10**8),
                             worst_bin_start_hz=600+bounds.index(worst),
                             sufficient_branch_resistance_normalized=int(max(damping).__ceil__()),
                             certified_inverse_gain_less_than='371/500',arithmetic='exact rational with upper square roots'))
    print(float(worst),600+bounds.index(worst))

if __name__=='__main__':
    main()
