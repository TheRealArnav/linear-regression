import numpy as np
import matplotlib.pyplot as mp



x = np.arange(1,11)
y = [20,22,22,23,24,26,26,27,28,30]
y = np.array(y)


x_mean = x.mean()
y_mean = y.mean()

m = np.sum((x-x_mean)*(y-y_mean))/np.sum((x-x_mean)**2)
c = y_mean - m * x_mean


y_pred = m*x + c

mp.scatter(x = x, y = y_pred)
mp.scatter(x = x, y = y)
mp.show()


error = np.sqrt(np.mean(y_pred-y)**2)

print(error)

from sklearn.linear_model import LinearRegression

lin_reg = LinearRegression()

x = x.reshape(-1,1)

lin_reg.fit(x,y)
print(lin_reg.coef_)
print(lin_reg.intercept_)
pred_y1 = lin_reg.predict(x)
print(y_pred - pred_y1)