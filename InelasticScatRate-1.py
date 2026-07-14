import math as m
import scipy.integrate as integrate
import numpy as np
import matplotlib.pyplot as plt

E = 2.2  #GeV
L = 1*10**(34) #e/s*cm^2
m_p = 0.938 #MeV -> GeV
alpha = 1/137
xVals = np.arange(1, 179, 0.1)
mu_p = 2.79
m_pi = 0.135  #GeV
m_eta = 0.548
B = 2 #Tm for the whole target, half for the incoming and outgoing, 
#leads to a 0.3 rad/GeV shift in psi to the left

#Parameters from the proton scattering paper, Bosted & Christy
Bp, B2p, Be = np.loadtxt('BranchParams.txt', unpack = True)
M, G, At0, a, b, c, Al0, d, e = np.loadtxt("1pParams.txt", unpack = True) 
sig0, a_tl, b_tl, c_tl, d_tl, e_tl = np.loadtxt("LTParams.txt", unpack= True)
X = [0.1446]
l = [1,0,2,3,0,1,3] # taken from pn paper, I assume they will be the same
#sig0 = sig0*1000
#At0 = At0*1000
#Al0 = Al0*1000

for k in range(6):
    X.append(0.215)

def nu(Ep):
    return E - Ep
def W2(theta, Ep):
    return m_p**2 + 2*m_p*nu(Ep) - Q2(theta, Ep)

def Q2(theta, Ep):
    return 4*E*Ep*np.sin(m.radians(theta)/2)**2

def Tau(theta, Ep):
    return Q2(theta, Ep)/(4 * m_p**2)
     
def GE(theta, Ep):
    return (1 + (Q2(theta, Ep)/0.71))**(-2)

def GM(theta):
    return GE(theta)*mu_p
            
def ep(theta, Ep):
    return (1 + 2*(1+((nu(Ep)**2)/Q2(theta, Ep)) )*np.tan(m.radians(theta/2))**2)**(-1)

def rate(theta_mi, theta_ma):
    func = lambda theta: dcsc(theta)*L*np.sin(theta)*2*np.pi*(3/17)
    return integrate.quad(func, m.radians(theta_mi), m.radians(theta_ma))

def Gamma(q2, Ep,theta, w2): #(GeV * str)^-1?
    return (alpha*Ep*(w2-m_p**2))/((2*np.pi)**2 * q2*m_p*E*(1-ep(theta, Ep)) )

def dcsc(theta, Ep): # cm^2 /(str * W^2)
    q2 = Q2(theta, Ep)
    w2= W2(theta, Ep)
    n = nu(Ep)
    return Gamma(q2, Ep, theta, w2)*((sigma_t(w2, q2) + ep(theta, Ep)*sigma_l(w2, q2, n))) *10**(-30) / abs(2*m_p + 4*E*np.sin(m.radians(theta/2))**2)
def Pcm2(Mm, Mr2):
    return ((Mr2 + m_p**2 - Mm**2)/(2*np.sqrt(Mr2)))**2 - m_p**2
def Pcm2_alt(Mm, Mr2):
    return ((Mr2 - m_p**2 + Mm**2)/(2*np.sqrt(Mr2)))**2 - Mm**2
    
def BWi(w2, i):
     Gt = 0
     Gg = 0
     Gt = 0
     K = (M[i]**2 - m_p**2 )/(2*m_p)
     Kcm = (M[i]**2 - m_p**2 )/(2*M[i])
    
     pcm_2 = Pcm2(m_pi, w2)
     pcm_2m = Pcm2(m_pi, M[i]**2)
     if Bp[i] != 0 and pcm_2 > 0 and pcm_2m >0 :     
         Gt += Bp[i]*G[i]*(np.sqrt(pcm_2)/np.sqrt(pcm_2m))**(2*l[i] + 1) * ( (pcm_2m + X[i]**2)/(pcm_2 + X[i]**2))**l[i] 
     
     pcm_2 = Pcm2(m_pi*2, w2)
     pcm_2m = Pcm2(m_pi*2, M[i]**2)
     if B2p[i] != 0 and pcm_2 > 0 and pcm_2m >0:
         Gt += (np.sqrt(w2)/M[i])*B2p[i]*G[i]*((np.sqrt(pcm_2)/np.sqrt(pcm_2m))**(2*l[i]+4)) * ( (pcm_2m + X[i]**2)/(pcm_2 + X[i]**2))**(l[i]+2) 
    
     pcm_2 = Pcm2(m_eta, w2) 
     pcm_2m = Pcm2(m_eta, M[i]**2) 
     if Be[i] != 0 and pcm_2 > 0 and pcm_2m >0:
         Gt += Be[i]*G[i]*(np.sqrt(pcm_2)/np.sqrt(pcm_2m))**(2*l[i]+1) * ( (pcm_2m+ X[i]**2)/(pcm_2 + X[i]**2))**l[i] 

     Gg = G[i]*(((w2 - m_p**2)/(Kcm*2*np.sqrt(w2)))**2) * ((Kcm**2 + X[i]**2)/ ((((w2-m_p**2)/(2*np.sqrt(w2)))**2) + X[i]**2))
     return (K*Kcm*4*m_p*np.sqrt(w2))*((w2 - m_p**2)**(-2)) * Gt*Gg/(G[i]*( (w2-M[i]**2)**2 +(M[i]*Gt)**2 ) )
     

def sigma_t(w2, q2):
    if w2 < (m_p+m_pi)**2:
        return 0
    sig_r = 0
    for i in range(7):
        sig_r += BWi(w2, i)*((At0[i]/((1 + q2/0.91)**c[i])) *( 1 + (a[i]*q2/(1+b[i]*q2))))**2
    sig_r *= np.sqrt(w2)
    sig_nr = 0
    xp = (1 + (w2 - (m_p + m_pi)**2)/(q2 + 0.05))**(-1)
    dw = np.sqrt(w2) - m_pi - m_p
    for i in range(2):
        sig_nr += (sig0[i]*dw**(i+1.5))/((q2+a_tl[i])**(b_tl[i] + (c_tl[i]*q2)+(d_tl[i]*(q2**2))))
        
    sig_nr = sig_nr * xp
    return  sig_r + sig_nr
    
def sigma_l(w2, q2, n):
     sig_r = 0
     for i in range(7):
         sig_r += BWi(w2, i)*(Al0[i]*q2*np.exp(-e[i]*q2)/(1 + d[i]*q2) )**2
     sig_r *= np.sqrt(w2) 
     if(w2 > (m_p + m_pi)**2):
         xp = (1 + (w2 - (m_p + m_pi)**2)/(q2 + 0.05))**(-1)
     else:
         xp = q2/(2*m_p*n)
     x = q2/(2*m_p*n)
     t = np.log(np.log((abs(q2+4.2802 )/ 0.33**2)  ))/np.log(4.280/0.33**2)
     if q2 != 0:
         sig_nr = sig0[2]*(( (1-xp)**(a_tl[2]+b_tl[2]))*(q2**c_tl[2])* (xp**(d_tl[2] + e_tl[2]*t)))/(  (1-x)*((q2+0.125)**(1+c_tl[2])) ) 
     else:
         sig_nr = 0
     return sig_nr + sig_r


def slope_pts(p1, x):
    import math as m
    t1 = m.radians(35)
    t2 = m.radians(16)
    p1 = m.radians(p1)
    x1 = np.sin(t1)*np.cos(p1)
    y1 = np.sin(t1)*np.sin(p1)
    m = np.tan(p1)
    L = lambda x:  m* (x - x1) + y1  
    y= L(x) 
    return m, x1, y1, y, L
def conv(n):
    xL = []
    yL= []
    t1 = np.arange(8, 16, 0.1)
    for i in t1:
        xL.append(np.sin(m.radians(i))*np.cos(m.radians((25/8)*(i-8)+n)))
        yL.append(np.sin(m.radians(i))*np.sin(m.radians((25/8)*(i-8)+n)))
    return xL, yL
def convf(n):
    xL = []
    yL= []
    t1 = np.arange(8, 16, 0.1)
    for i in t1:
        xL.append(np.sin(m.radians(i))*np.cos(m.radians((25/8)*(i-8)+n)))
        yL.append(-1*np.sin(m.radians(i))*np.sin(m.radians((25/8)*(i-8)+n)))
    return xL, yL
def graph_CLAS():
            
    xVals2 = np.arange(0,1,0.1)
    xVals3 = np.arange(-1,0.1,0.1)
    
    plt.plot(xVals2, slope_pts(25, xVals2)[3])
    plt.plot(xVals2, slope_pts(335, xVals2)[3])
    plt.plot(xVals2, slope_pts(85, xVals2)[3])
    plt.plot(xVals2, slope_pts(35, xVals2)[3])
    plt.plot(xVals2, slope_pts(325, xVals2)[3])
    plt.plot(xVals2, slope_pts(275, xVals2)[3])
    
    plt.plot(xVals3, slope_pts(95, xVals3)[3])
    plt.plot(xVals3, slope_pts(145,  xVals3)[3])
    plt.plot(xVals3, slope_pts(155,  xVals3)[3])
    plt.plot(xVals3, slope_pts(205,  xVals3)[3])
    plt.plot(xVals3, slope_pts(215,  xVals3)[3])
    plt.plot(xVals3, slope_pts(265,  xVals3)[3])
    
    plt.ylim(-1, 1)
    plt.plot(conv(60)[0], conv(60)[1])
    plt.plot(conv(120)[0], conv(120)[1])
    plt.plot(conv(180)[0], conv(180)[1])
    plt.plot(conv(240)[0], conv(240)[1])
    plt.plot(conv(300)[0], conv(300)[1])
    plt.plot(conv(0)[0], conv(0)[1])
    
    plt.plot(convf(60)[0], convf(60)[1])
    plt.plot(convf(120)[0], convf(120)[1])
    plt.plot(convf(180)[0], convf(180)[1])
    plt.plot(convf(240)[0], convf(240)[1])
    plt.plot(convf(300)[0], convf(300)[1])
    plt.plot(convf(0)[0], convf(0)[1])
    
    plt.ylim(-0.7, 0.7)
    plt.xlim(-0.7, 0.7)
    plt.xlabel('x (per path length, s = 1m)')
    plt.ylabel('y (per path length, s = 1m)')
    plt.title('Graph of CLAS detector acceptance') 
def check_MC(phi, theta, Ep):
    x = np.sin(m.radians(theta)) * np.cos(m.radians(phi))
    y = np.sin(m.radians(theta)) * np.sin(m.radians(phi))
    z = np.cos(m.radians(theta))
    I,A = False, False
    s = np.sqrt(z**2 + x**2) 
    
    psi_pp = np.arctan2(x,z) + 2*(np.arcsin(0.15/(E)) -np.arcsin(0.15/(Ep))) # + beam field affect, skipping prime in favor of prime prime for the rest
    theta_pp = np.arccos(s / (m.sqrt(1 + np.tan(psi_pp)**2))) 
    
    if(theta_pp>m.radians(8) and theta_pp<m.radians(35)):
        phi_pp = np.sign(y)*np.arccos((1/np.sin(theta_pp)) * np.sign(psi_pp)*(s / np.sqrt(1 + np.tan(psi_pp)**(-2)))) 
    else:
        return False
    
    if(abs(y) <= np.sin(m.radians(25)) and abs(m.degrees(psi_pp))<65): #Does it go through the aperature
        A = True
    else: 
        A = False
    
    theta_pp = m.degrees(theta_pp)
    phi_pp = m.degrees(phi_pp)
   
    x_pp = np.sin(m.radians(theta_pp)) * np.cos(m.radians(phi_pp))
    y_pp = np.sin(m.radians(theta_pp)) * np.sin(m.radians(phi_pp))
   
    if(theta_pp>8 and theta_pp<16):
        r = (25/8)*(theta_pp-8)
    else:
        r = 25
    
    dets = [300,0,60,120,180,240]
    for i in range(3):
        L1 = slope_pts(dets[i] + r, 0)[4]
        L2 = slope_pts(dets[i] - r, 0)[4]
        if(L1(x_pp) > y_pp and L2(x_pp) < y_pp):
            I = True
    for i in range(3,6):
        L1 = slope_pts(dets[i] + r, 0)[4]
        L2 = slope_pts(dets[i] - r, 0)[4]
        if(L1(-1*x_pp) > y_pp and L2(-1*x_pp) < y_pp):
            I = True

    if( theta_pp>35 or theta_pp < 8 ):
        I = False
    #    print(theta_pp)
    if(False): #plotting the Monte Carlo
        if(I and A):
            plt.plot(x_pp,y_pp,'go', color = 'green')
        elif(not I and A): 
            plt.plot(x_pp,y_pp,'go', color = 'red')
    return (I and A)                
def MC_plot(nT, tmn, tmx, pmn, pmx, Ep):
    phi = 0
    theta = 0
    count = 0
    hits = []
    for i in range(nT):
        phi = np.random.uniform(pmn*10, pmx*10)/10
        theta = np.random.uniform(tmn*10, tmx*10)/10
        
        if(check_MC(phi, theta, Ep)):
            count += dcsc(theta, Ep)*np.sin(m.radians(theta))*m.radians(tmx-tmn)*m.radians(pmx-pmn)*L
   # graph_CLAS()
    plt.show()
    return count/nT

def bin_W(nT, t, pmn, pmx):
    ratio =  []
    wVals = np.arange(1.1, 3.1, 0.1)
    cVals = []
    
    #tVals = np.arange(tmn, tmx, 1)
    rt = 1
    for i in range(len(wVals)):
        Ep = (m_p**2 + 2*m_p*E - wVals[i])/(2*m_p + 4*E*np.sin(m.radians(t/2))**2)
        count = 0    
        cnt = 0
        for j in range(nT):
            phi  = np.random.uniform(pmn, pmx)  
            if(check_MC(phi, t, Ep)):
                   count += dcsc(t, Ep)*np.sin(m.radians(t))*m.radians(3)*m.radians(pmx-pmn)*L*0.1   
                   cnt += 1
        cVals.append(rt*count/nT)
        ratio.append(cnt/nT)
  #  plt.plot(wVals, cVals, label = "Counts at theta = " + str(t))
   # plt.clf()
   # plt.plot(wVals, ratio)
    return wVals, cVals


def bin_T(nT, w2, pmn, pmx):
    ratio =  []
    tVals = np.arange(6, 35, 1)
    cVals = []
    
    #tVals = np.arange(tmn, tmx, 1)
    rt = 1
    for i in range(len(tVals)):
        Ep = (m_p**2 + 2*m_p*E - w2)/(2*m_p + 4*E*np.sin(m.radians(tVals[i]/2))**2)
        count = 0    
        cnt = 0
        for j in range(nT):
            phi  = np.random.uniform(pmn, pmx)  
            if(check_MC(phi, tVals[i], Ep)):
                   count += dcsc(tVals[i], Ep)*np.sin(m.radians(tVals[i]))*m.radians(1)*m.radians(pmx-pmn)*L*Ep   
                   cnt += 1
        cVals.append(rt*count/nT)
        ratio.append(cnt/nT)
    #plt.plot(wVals, ratio)
    plt.show()
    plt.clf()
    return tVals, cVals

    
def plot_cnts():
    from matplotlib import cm
    tVals, eVals, cVals = bin_W(10, 1, 40, 0, 360)
    fig, ax = plt.subplots(subplot_kw = dict( projection =  '3d'))
    from matplotlib.colors import LightSource
    ls = LightSource(270, 45)
    X , Y = np.meshgrid(eVals, tVals)
    ax.plot_surface(X, Y, cVals, vmin = cVals.min(), cmap=cm.Greens )
    ax.set_ylabel("theta")
    ax.set_xlabel("E'")
    ax.set_zlabel("Counts")
    ax.set_title("Counts at " + str(E) + " GeV")
    ax.view_init(45, 0)
    print(cVals[0][0])
    plt.show()
#plot_cnts()

ws = [1.1, 1.2, 1.3, 1.4]
ts = np.arange(8, 35)
'''
for w2 in ws:
    tVals, cVals = bin_T(100, w2, 0, 360)
    plt.plot(tVals, cVals)
    plt.xlabel("Theta")
    plt.ylabel("Counts")
    plt.title("Counts at theta = " + str(w2))
    plt.show()
    plt.clf()
'''





fig = plt.figure()
ax = plt.subplot(111)
box = ax.get_position()
ax.set_position([box.x0, box.y0, box.width * 0.8, box.height])

# Put a legend to the right of the current axis

ax.set_xlabel("W^2(GeV)")
ax.set_ylabel("Counts per second")
ax.title.set_text("Counts at E = " + str(E))
for i in range(0, len(ts), 3 ):
    wVals, cVals = bin_W(1000, ts[i], 0, 360)
    ax.plot(wVals, cVals, label = 'theta = ' + str(i))
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()

