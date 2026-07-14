##### THIS ASSUMES THE MO AND TSAI DEFINITION OF SOFT TPE
#Schmidt made this program to calculate several variables, seems like it's inelastic but taking 
#awhile to load
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import spence

mP=0.938272 #GeV
alpha=0.0072973525693 #
muP=2.793

integration_step=1.E-4

useGauss=True   # True means Gauss model, False means Regge model

def kinematics_ok(eps,QSq):
    if (QSq < 2.):
        return False

    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq

    if (s < mP*mP):
        return False

    u=QSq + 2.*mP*mP - s
    
    if (-u < mP*mP):
        return False

    return True
    

def sq(x):
    return x*x

def dilog(x):
    return spence(1.-x)

def real_f1tilde_hard(shat,QSq): # Eq 24
    uhat = QSq - shat
    
    return alpha * (0.5 * np.log(np.abs(shat/uhat)) + 0.5*sq(np.pi)
                    + 0.25 *QSq * ( sq(np.log(np.abs(shat/QSq))) / uhat
                                    - sq(np.log(np.abs(uhat/QSq)))/shat
                                    - sq(np.pi)/shat))


def real_f3tilde(shat,QSq):  # Eq 25
    uhat = QSq - shat

    return alpha/(shat*uhat) * (shat * np.log(np.abs(shat/QSq)) + uhat * np.log(np.abs(uhat/QSq)) +
                                0.5*(shat - uhat)*(shat/uhat * sq(np.log(np.abs(shat/QSq))) 
                                                   - uhat/shat * sq(np.log(np.abs(uhat/QSq))) - uhat/shat * sq(np.pi)))


def imag_f1tilde_hard(shat,QSq): # Eq 29
    uhat = QSq - shat

    return -alpha * (0.5*QSq/uhat *np.log(shat/QSq) + 0.5)


def imag_f3tilde(shat,QSq): # Eq 30
    uhat = QSq - shat

    return -alpha /uhat * ((shat-uhat)/uhat * np.log(shat/QSq) + 1.)


def uv(x):
    return 0.262 * np.power(x,-0.69)*np.power(1.-x,3.50)*(1. + 3.83*np.sqrt(x) + 37.65*x)

def dv(x):
    return 0.061 * np.power(x,-0.65)*np.power(1.-x,4.03)*(1. + 49.05*np.sqrt(x) + 8.65*x)

def duv(x):
    return 0.505 * np.power(x,-0.33)*np.power(1.-x,3.428)*(1. + 2.179*np.sqrt(x) + 14.57*x)

def ddv(x):
    return -0.0185*np.power(x,-0.73)*np.power(1.-x,3.864)*(1. + 35.47*np.sqrt(x) + 28.97*x)

def Hsum_gauss(x,QSq):
    sigma=0.8
    return np.exp(-(1.-x)*QSq/(4.*x*sigma))*( 4./9. * uv(x) + 1./9. * dv(x) )

def Htildesum_gauss(x,QSq):
    sigma=0.8
    return np.exp(-(1.-x)*QSq/(4.*x*sigma))*( 4./9. * duv(x) + 1./9. * ddv(x) )

def Esum_gauss(x,QSq):
    sigma=0.8
    return sq(1.-x)*np.exp(-(1.-x)*QSq/(4.*x*sigma)) * ( 1.673 / 1.377 * 4./9. * uv(x) - 2.033/0.7554/9. * dv(x))

def Hsum_regge(x,QSq):
    return np.power(x,1.098*QSq*(1.-x))*( 4./9. * uv(x) + 1./9. * dv(x) )

def Htildesum_regge(x,QSq):
    return np.power(x,1.000*QSq*(1.-x))*( 4./9. * duv(x) + 1./9. * ddv(x) )

def Esum_regge(x,QSq):
    return np.power(x,1.158*QSq*(1.-x))*( 1.673 / 1.377 * 4./9. * np.power(1.-x,1.52)*uv(x) - 2.033/0.7554/9.*np.power(1.-x,0.31)*dv(x))

def Hsum(x,QSq):
    if useGauss:
        return Hsum_gauss(x,QSq)
    else:
        return Hsum_regge(x,QSq)

def Htildesum(x,QSq):
    if useGauss:
        return Htildesum_gauss(x,QSq)
    else:
        return Htildesum_regge(x,QSq)

def Esum(x,QSq):
    if useGauss:
        return Esum_gauss(x,QSq)
    else:
        return Esum_regge(x,QSq)

def real_A(s,QSq): # Eq 45
    u = QSq + 2.*sq(mP) - s
    eta = (s - u - 2.*np.sqrt(sq(sq(mP)) - s*u))/(QSq + 4.*mP*mP) # Eq 38

    integral=0.

    for x in np.arange(0.5*integration_step,1.,integration_step):

        shat = sq(x+eta)*QSq/(4.*x*eta) # Eq 39
        uhat = QSq - shat

        integral += integration_step * ((shat - uhat)*real_f1tilde_hard(shat,QSq) - shat*uhat*real_f3tilde(shat,QSq)) / (x*(s-u)) * (Hsum(x,QSq) + Esum(x,QSq))

    return integral

def imag_A(s,QSq):
    u = QSq + 2.*sq(mP) - s
    eta = (s - u - 2.*np.sqrt(sq(sq(mP)) - s*u))/(QSq + 4.*mP*mP) # Eq 38

    integral=0.
    for x in np.arange(0.5*integration_step,1.,integration_step):

        shat = sq(x+eta)*QSq/(4.*x*eta) # Eq 39
        uhat = QSq - shat

        integral += integration_step * ((shat - uhat)*imag_f1tilde_hard(shat,QSq) - shat*uhat*imag_f3tilde(shat,QSq)) / (x*(s-u)) * (Hsum(x,QSq) + Esum(x,QSq))

    return integral

def real_B(s,QSq):
    tau = QSq/(4.*mP*mP)

    u = QSq + 2.*sq(mP) - s
    eta = (s - u - 2.*np.sqrt(sq(sq(mP)) - s*u))/(QSq + 4.*mP*mP) # Eq 38

    integral=0.
    for x in np.arange(0.5*integration_step,1.,integration_step):

        shat = sq(x+eta)*QSq/(4.*x*eta) # Eq 39
        uhat = QSq - shat

        integral += integration_step * ((shat - uhat)*real_f1tilde_hard(shat,QSq) - shat*uhat*real_f3tilde(shat,QSq)) / (x*(s-u)) * (Hsum(x,QSq) - tau*Esum(x,QSq))

    return integral
    

def imag_B(s,QSq):
    tau = QSq/(4.*mP*mP)

    u = QSq + 2.*sq(mP) - s
    eta = (s - u - 2.*np.sqrt(sq(sq(mP)) - s*u))/(QSq + 4.*mP*mP) # Eq 38

    integral=0.
    for x in np.arange(0.5*integration_step,1.,integration_step):

        shat = sq(x+eta)*QSq/(4.*x*eta) # Eq 39
        uhat = QSq - shat

        integral += integration_step * ((shat - uhat)*imag_f1tilde_hard(shat,QSq) - shat*uhat*imag_f3tilde(shat,QSq)) / (x*(s-u)) * (Hsum(x,QSq) - tau*Esum(x,QSq))

    return integral
    
def real_C(s,QSq):
    u = QSq + 2.*sq(mP) - s
    eta = (s - u - 2.*np.sqrt(sq(sq(mP)) - s*u))/(QSq + 4.*mP*mP) # Eq 38

    integral=0.
    for x in np.arange(0.5*integration_step,1.,integration_step):

        shat = sq(x+eta)*QSq/(4.*x*eta) # Eq 39

        integral += integration_step * real_f1tilde_hard(shat,QSq) /x * Htildesum(x,QSq) 

    return integral

    
def imag_C(s,QSq):
    u = QSq + 2.*sq(mP) - s
    eta = (s - u - 2.*np.sqrt(sq(sq(mP)) - s*u))/(QSq + 4.*mP*mP) # Eq 38

    integral=0.
    for x in np.arange(0.5*integration_step,1.,integration_step):

        shat = sq(x+eta)*QSq/(4.*x*eta) # Eq 39

        integral += integration_step * imag_f1tilde_hard(shat,QSq) /x * Htildesum(x,QSq) 

    return integral

def Gdipole(QSq):
    return 1./sq(1. + QSq/0.71)

def GMp(Q2):
    Q=np.sqrt(Q2)
    Q3=Q*Q2
    Q4=Q2*Q2
    Q5=Q*Q4

    return muP/(1. + 0.116*Q + 2.874*Q2 + 0.241*Q3 + 1.006*Q4 + 0.345*Q5)
    #return muP*Gdipole(Q2)

def GEp(QSq):
    return GMp(QSq)/muP * (1. - 0.13*(QSq-0.04))
    #return Gdipole(QSq)

def real_F3(eps,QSq):  # Eq 44
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq

    return mP*mP*(1.+eps)/(2.*eps*nu) * (real_A(s,QSq) - real_C(s,QSq))

def imag_F3(eps,QSq):  # Eq 44
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq

    return mP*mP*(1.+eps)/(2.*eps*nu) * (imag_A(s,QSq) - imag_C(s,QSq))

def real_dGM(eps,QSq):
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq
    
    return real_C(s,QSq)

def imag_dGM(eps,QSq):
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq
    
    return imag_C(s,QSq)
    
def real_dGE(eps,QSq):
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq

    return -(1.+eps)/(2.*eps)*(real_A(s,QSq)-real_C(s,QSq)) + np.sqrt((1.+eps)/(2.*eps))*real_B(s,QSq)
    
def imag_dGE(eps,QSq):
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq

    return -(1.+eps)/(2.*eps)*(real_A(s,QSq)-real_C(s,QSq)) + np.sqrt((1.+eps)/(2.*eps))*real_B(s,QSq)

def sigma_red(eps,QSq):
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))

    return sq(GMp(QSq)) + eps/tau * sq(GEp(QSq)) + (2.*GMp(QSq)*(real_dGM(eps,QSq) + eps*nu/sq(mP)*real_F3(eps,QSq))
                                                    + 2.*eps/tau*GEp(QSq)*(real_dGE(eps,QSq) + nu/sq(mP)*real_F3(eps,QSq)))

def sigma_red_1gamma(eps,QSq):
    tau=QSq/(4.*mP*mP)

    return sq(GMp(QSq)) + eps/tau * sq(GEp(QSq))

def R2gamma(eps,QSq):
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq

    ReA=real_A(s,QSq)
    ReB=real_B(s,QSq)
    ReC=real_C(s,QSq)

    sigHard = (1.+eps)*GMp(QSq)*ReA + (1.-eps)*GMp(QSq)*ReC + np.sqrt(2.*eps*(1.+eps))/tau * GEp(QSq) * ReB # Eq. 50
    sigRed1g = sigma_red_1gamma(eps,QSq)*(1.+np.pi*alpha)   # Eq. 51, 52

    return (sigRed1g - sigHard)/(sigRed1g + sigHard)

def An(eps,QSq): # Eq 55 ---> This is the normal single spin asymmetry
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq

    return np.sqrt(2.*eps*(1.+eps)/tau) / sigma_red(eps,QSq) * ( GEp(QSq) * imag_A(s,QSq) - np.sqrt((1.+eps)/(2.*eps))*GMp(QSq) * imag_B(s,QSq))

# Function for converting between Maximon and Tjon and Mo and Tsai definitions of soft TPE
def deltaDiffMaxMo(QSq,eps):
    tau=QSq/(4.*mP*mP)
    cosTheta = ((3.*eps-1.)/(2.*eps) + tau)/((1.+eps)/(2.*eps) + tau)
    E1 = QSq/(4.*mP) * ( 1. + np.sqrt(1. + 8.*mP*mP/(QSq*(1.-cosTheta))))
    E3 = E1 - QSq / (2.*mP)
    E4 = E1 + mP - E3
    p4 = np.sqrt(E4*E4 - mP*mP)
    eta = E1/E3
    rho = np.sqrt(QSq + 4*mP*mP)
    x = np.power((rho+np.sqrt(QSq)),2.)/(4.*mP*mP)
    beta4 = p4/E4

    maxEl = 2.*alpha/np.pi * (dilog(1. - eta/x) - dilog(1. - 1./(eta*x)))

    motEl = -alpha/np.pi * (dilog((E3-mP)/E1) - dilog(mP*(mP-E3)/(2.*E3*E4 - mP*E1)) + dilog(2.*E3*(mP-E3)/(2.*E3*E4-mP*E1))
                            + np.log(np.fabs((2.*E3*E4-mP*E1)/(E1*(mP-2.*E3))))*np.log(0.5*mP/E3)
                            -dilog((E3-E4)/E3) + dilog(mP*(E4-E3)/(2.*E1*E4 - mP*E3)) - dilog(2.*E1*(E4-E3)/(2.*E1*E4-mP*E3))
                            - np.log(np.fabs((2.*E1*E4-mP*E3)/(E3*(mP-2.*E1))))*np.log(0.5*mP/E1)
                            - dilog((E1-mP)/E1) + dilog((mP-E1)/E1) - dilog(2.*(mP-E1)/mP)
                            - np.log(np.fabs(mP/(2.*E1-mP)))*np.log(0.5*mP/E1)
                            + dilog((E3-mP)/E3) - dilog((mP-E3)/E3) + dilog(2.*(mP-E3)/mP)
                            + np.log(np.fabs(mP/(2.*E3-mP)))*np.log(0.5*mP/E3))

    deltaDiff = maxEl - motEl - 2.*alpha/np.pi * np.log(eta)*np.log(QSq*x / (4.*E1*E3))

    return deltaDiff


epsVals=np.arange(0.01,1.,0.01)


"""
# These are for fig 3
plt.plot(epsVals,sigma_red(epsVals,3.25)/sq(muP*Gdipole(3.25)),'-b')
plt.plot(epsVals,sigma_red_1gamma(epsVals,3.25)/sq(muP*Gdipole(3.25)),'--b')
plt.plot(epsVals,sigma_red(epsVals,4.)/sq(muP*Gdipole(4.)),'-c')
plt.plot(epsVals,sigma_red_1gamma(epsVals,4.)/sq(muP*Gdipole(4.)),'--c')
plt.plot(epsVals,sigma_red(epsVals,5.)/sq(muP*Gdipole(5.)),'-g')
plt.plot(epsVals,sigma_red_1gamma(epsVals,5.)/sq(muP*Gdipole(5.)),'--g')
plt.plot(epsVals,sigma_red(epsVals,6.)/sq(muP*Gdipole(6.)),'-r')
plt.plot(epsVals,sigma_red_1gamma(epsVals,6.)/sq(muP*Gdipole(6.)),'--r')
plt.show()
"""
"""
# These are for figure 8
epsVals2=np.arange(0.46,1.,0.01)
epsVals5=np.arange(0.26,1.,0.01)
epsVals9=np.arange(0.16,1.,0.01)
plt.plot(epsVals,np.ones_like(epsVals),'--k')
plt.plot(epsVals2,R2gamma(epsVals2,2.0),'-k')
plt.plot(epsVals5,R2gamma(epsVals5,5.0),'--r')
plt.plot(epsVals9,R2gamma(epsVals9,9.0),'-g')
plt.show()
"""


def QSqOfEEps(E,eps):
    return 2.*mP*(np.sqrt((mP + (2.*E + mP)*(1.-eps)/(2.*eps))**2 + 4.*E*E*(1.-eps)/(2.*eps)) - mP - (2.*E + mP)*(1.-eps)/(2.*eps))

def thetaDegOfEEps(E,eps):
    return 360./np.pi * np.arctan(np.sqrt(0.5*(1./eps - 1.)/(1. + QSqOfEEps(E,eps)/(4.*mP*mP))))

E1=4.4
QSqMax=4.*E1*E1*mP/(mP+2.*E1)
QSqs = []
thetas = []
Q2s = []
Ans= []
 # Make data -> epsilon,Qsq, theta, An 
for eps in epsVals:
    QSq = QSqOfEEps(E1,eps)
    
    if (QSq > QSqMax):
        continue

    if (QSq < 2.):
        continue

    thetaDeg = thetaDegOfEEps(E1,eps)
    s=mP*mP+2.*E1*mP
    u=QSq + 2.*mP*mP - s

    if (u>-0.5*mP*mP):
        continue

    #print(eps,QSq,thetaDeg,R2gamma(eps,QSq))
   # print(eps,QSq,thetaDeg,An(eps,QSq))
    thetas.append(thetaDeg)
    QSqs.append(QSq)
    Ans.append(Ans)

plt.plot(QSqs, Ans)        

"""
for eps in [0.742]:
    for QSq in np.arange(1.,8.,.5):
        print("{0:.3g} {1:.4g}".format(QSq,R2gamma(eps,QSq)))
"""

"""
QSq=5.
for eps in epsVals:
    tau=QSq/(4.*mP*mP)
    nu = mP*mP*np.sqrt(tau*(1.+tau)*(1.+eps)/(1.-eps))
    s = 2.*nu + mP*mP+0.5*QSq
    u=QSq + 2.*mP*mP - s
    
    if (u>-0.5*mP*mP):
        continue    
    
    print(eps,R2gamma(eps,QSq))
    #print(eps,R2gamma(eps,QSq)+2.*deltaDiffMaxMo(QSq,eps))  ## Converted to Max+Tjon
"""
