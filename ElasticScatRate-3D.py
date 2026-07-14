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

def dcsc(theta, Ep):
    q2 = Q2(theta, Ep)
    w2= W2(theta, Ep)
    n = nu(Ep)
    return Gamma(q2, Ep, theta, w2)*((sigma_t(w2, q2) + ep(theta, Ep)*sigma_l(w2, q2, n)))

def BWi(w2, i):
     Gt = 0
     Gg = 0
     Gt = 0
     K = (M[i]**2 - m_p**2 )/(2*m_p)
     Kcm = (M[i]**2 - m_p**2 )/(2*M[i])
    
     pcm_2 = (((w2 - m_p**2 + m_pi**2)/(2*np.sqrt(w2)))**2 - m_pi**2 )
     pcm_2m = (((M[i]**2 -m_p**2+m_pi**2)/(2 * M[i]))**2 - m_pi**2 )
     pcm_2 = abs(pcm_2)
     
     Gt += Bp[i]*G[i]*(np.sqrt(pcm_2)/np.sqrt(pcm_2m))**(2*l[i] + 1) * ( (pcm_2m + X[i]**2)/(pcm_2 + X[i]**2))**l[i] 
    # print(pcm_2)
    # print(pcm_2m)
     
     pcm_2 = (((w2 -m_p**2+(m_pi*2)**2)/(2*np.sqrt(w2))   )**2 - (2*m_pi)**2 )
     pcm_2m = (((M[i]**2 - m_p**2 + (m_pi*2)**2)/(2*M[i]))**2 -(2* m_pi)**2 )
     pcm_2 = abs(pcm_2)
     Gt += (np.sqrt(w2)/M[i])*B2p[i]*G[i]*(np.sqrt(pcm_2)/np.sqrt(pcm_2m))**(2*l[i]+4) * ( (pcm_2m+ X[i]**2)/(pcm_2 + X[i]**2))**(l[i]+2) 
    
     pcm_2 = (((w2 - m_p**2+(m_eta)**2)/(2*np.sqrt(w2))   )**2 - m_eta**2) 
     pcm_2m = (((M[i]**2 -m_p**2+(m_eta)**2)/(2*M[i]))**2 - m_eta**2) 
     pcm_2m = abs(pcm_2m)
     pcm_2 = abs(pcm_2)
     Gt += Be[i]*G[i]*(np.sqrt(pcm_2)/np.sqrt(pcm_2m))**(2*l[i]+1) * ( (pcm_2m+ X[i]**2)/(pcm_2 + X[i]**2))**l[i] 


     Gg = G[i]*((w2 - m_p**2)/(Kcm*2*np.sqrt(w2)))**2 * (Kcm**2 + X[i]**2)/ (((w2-m_p**2  )/(2*np.sqrt(w2))) + X[i]**2)
     return (K*Kcm*4*m_p*np.sqrt(w2))*((w2 - m_p**2)**(-2)) * Gt*Gg/(G[i]*( (w2-M[i]**2)**2 +(M[i]*Gt)**2 ) )
     

def sigma_t(w2, q2):
    sig_r = 0
    for i in range(7):
        sig_r += BWi(w2, i)*((At0[i]/((1 + q2/0.91)**c[i])) *( 1 + (a[i]*q2/(1+b[i]*q2))))**2
    sig_r *= np.sqrt(w2)
    sig_nr = 0
 #   if(w2 > (m_p + m_pi)**2):
  
    xp = (1 + (w2 - (m_p + m_pi)**2)/(q2 + 0.05))**(-1)
#    else:
 #       xp = q2/(2*m_p*nu(Ep))
    dw = np.sqrt(w2) - m_pi
    for i in range(2):
        sig_nr += (sig0[i]*dw**(i+3/2))/((q2+a_tl[i])**(b_tl[i]+c_tl[i]*q2+d_tl[i]*(q2**2)))
        
    sig_nr *= xp
    return sig_nr + sig_r
    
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
     
     sig_nr = sig0[2]*(( (1-xp)**(a_tl[2]+b_tl[2]))*(q2**c_tl[2])* (xp**(d_tl[2] + e_tl[2]*t)))/(  (1-x)*((q2+0.125)**(1+c_tl[2])) ) 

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
    for i in range(nT):
        phi = np.random.uniform(pmn*10, pmx*10)/10
        theta = np.random.uniform(tmn*10, tmx*10)/10
        if(check_MC(phi, theta)):
            count += dcsc(theta, Ep)*np.sin(m.radians(theta))*m.radians(tmx-tmn)*m.radians(pmx-pmn)*L
   # graph_CLAS()
    plt.show()
    return count/nT
def bin_MC(nT, tmn, tmx, pmn, pmx):
    ratio =  []
    rt = 1*600 # time running in s
    if E == 2.2:        
        eVals = np.arange(0.7, 1.4, 0.1)
    if E == 4.4:
        eVals = np.arange(1.7, 2.3, 0.1)
    if E == 6.6:
        eVals = np.arange(2.4, 2.8, 0.1)
    cVals = np.zeros((tmx - tmn, len(eVals)))
    tVals = np.arange(tmn, tmx, 1)
    for i in range(len(eVals)): # over Ep    
        for t in range(len(tVals)): # over thetas
           phi = 0
           count = 0
           hit = 0
           for j in range(nT):
               phi = np.random.uniform(pmn, pmx)
               if(check_MC(phi, tVals[t], eVals[i])):
                   count += dcsc(tVals[t], eVals[i])*np.sin(m.radians(tVals[t]))*m.radians(1)*m.radians(pmx-pmn)*L    
                   hit += 1
           cVals[t][i] = (rt*count/nT)
           ratio.append(hit/nT)
           '''
    plt.plot(xVals, ratio, color = 'b')
    plt.xlabel("Angle (beam frame)")
    plt.ylabel("Ratio of detector hits to total simulated e-")
    plt.title("Hit ratio at " + str(E) + " GeV")
    plt.show()
    '''
    return tVals, eVals, cVals
    
def plot_cnts():
    from matplotlib import cm
    tVals, eVals, cVals = bin_MC(100, 1, 40, 0, 360)
    fig, ax = plt.subplots(subplot_kw = dict( projection =  '3d'))
    from matplotlib.colors import LightSource
    ls = LightSource(270, 45)
    X , Y = np.meshgrid(eVals, tVals)
    ax.plot_surface(X, Y, cVals, vmin = cVals.min(), cmap=cm.Greens )
    ax.set_ylabel("theta")
    ax.set_xlabel("E'")
    ax.set_zlabel("Counts")
    ax.set_title("Coutns at " + str(E) + " GeV")
    ax.view_init(45, 60)
    plt.show()
plot_cnts()
'''
E = 4.4
eVals = np.arange(0, 10, 0.1)
tVals = np.arange(0, 36, 35)
for t in tVals:
    plt.plot(eVals, W2(t, eVals), label = "theta =" + str(t))


plt.xlabel("Ep")
plt.legend()
plt.ylabel("W2") # [1.1, 3.1]
plt.ylim(1.1, 3.3)
plt.xlim(1.6, 2.4)
plt.show()

wVals = np.arange(1, 4, 0.05)
theta = 12.45
E = 3.118

csVals = []
pcms = []
pcm2= []
xVals = np.arange(0, 7, 1)

#pcm_2m = abs(((M[i]**2 +m_p**2-m_pi**2)/(2 * M[i]**2))**2 - m_p**2 )

for i in xVals:
    pcms.append(   (((M[i]**2 -m_p**2+(2*m_pi)**2)/(2*M[i]))**2 - (2*m_pi)**2) )
#plt.plot(wVals, csVals)

for w2 in wVals:
    Ep = (m_p**2 + 2*m_p*E - w2)/(2*m_p + 4*E*np.sin(m.radians(theta/2))**2)
 
    csVals.append(dcsc(theta, Ep))
    pcm2.append( (((w2 -m_p**2+(m_eta)**2)/(2*np.sqrt(w2)))**2 - (m_eta)**2))
plt.ylabel("ub/(Sr GeV)")
plt.xlabel("W^2(GeV)")
plt.plot(wVals, csVals)
#3plt.plot(xVals, pcms)
#plt.plot(wVals, pcm2)
plt.show()
'''


