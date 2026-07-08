'''

First read the calibration file
Then, we are going to use a PID loop to navigate to and lock onto the correct zero crossing 
    (lock onto the quadrature point at the voltage with the smallest stdev in linearity) of the NDI.
Once we are at quadrature, we can perform a few tests.
- First, we utilize the piezo response function (via integration) to apply a displacement of precisely 1 wavelength (1550nm). 
    Measure the resulting error against our model's predicted profile, and then repeat this (PID back to lock, apply voltage, measure) 5 times.
   adjust the transfer function accordingly to minimize the error, until we have a very good model of the displacement 

- Next, we test the displacement estimation function. Once the piezo transfer function 
    is determined precisely (reduce the mean and stdev error sufficiently), 
    we navigate to quadrature, and then apply a precise displacement of 0.1nm, 1nm, 10nm, 100nm. Between each measurement return to quadrature.
    Then, we calculate the predicted displacement via the estimation function. We should plot the error for each displacement.



'''