import matplotlib.pyplot as plt 
import numpy as np

#E vs. E' plot
vShift = 0.75
func = lambda x: vShift + np.e**(-2000*x**2)
xVals = np.linspace(-0.25,0.25, 200)
yVals = func(xVals)
xVals2 = np.linspace(-0.08,0.08, 100)

plt.fill_between(xVals, [0]*len(xVals), [vShift]*len(xVals), facecolor = 'wheat', label = 'Quasi-elastic background')  
plt.fill_between(xVals2, [vShift]*len(xVals2), func(xVals2), facecolor = 'lightgreen', label = 'e-p cross section')  

plt.plot(xVals, yVals, color = 'k')
plt.ylim(0, np.max(yVals) * 1.1)
plt.gca().set_yticklabels([])
plt.xlabel("E' (GeV)")
plt.ylabel("N * diff cross section")
plt.legend(loc = 'upper center', bbox_to_anchor = (0.5,-0.15), fancybox = True, shadow = True, ncol = 2 )
plt.title("")
plt.show()