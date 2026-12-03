# bf-tiger
Thermodynamic integration with Gaussian-process estimation and regression 

## Overview

BF-tiger is a C progrma that implements the tiger (for thermodynamic integration with Gaussian-process estimation and regression) algorithm for calculating the log marginal likelihood under a model or the log Bayes factor between two models.

The standard thermodynamic integration (Lartillot and Philippe 2006) integrates the expected log likelihood across power posteriors using numerical integration rules such as the trapezoid method and suffers from a discretisation bias.  Also the integrand, the expected log likelihood at different temperatures, is not calculated analytically but estimated using MCMC samples, with Monte Carlo sampling errors.  Tiger formalises some early ideas to use Gaussian quadrature to help reduce the discretisation bias (Rannala & Yang 2017), and to smooth the integrand before applying quadrature (Thawornwattana et al. 2023).  It uses a Gaussian process to smooth the integrand taking into account MC sampling errors.  An arc-length transform of the inverse temperature is applied to account for the fact that Monte Carlo errors tend to be larger at \beta near 0 than near 1.  

## Commands for compiling and running the program
gcc -o bf-tiger -g -O3 bf-tiger.c tools.c -lm  <br>
bf-tiger <datafiename> <#quadrature points>  <br>
bf-tiger lizards-UDI-ho-summary.txt 64  <br>
bf-tiger 

## Input data format
The input data file has 5 columns, which are summaries of the MCMC samples at different inverse temperature (\beta).  Here is the example data file lizards-UDI-ho-summary.txt, which has 64 lines for the 64 quadrature points (temperatures):
     beta            w             ElnL      varElnL <br>
 0.000347     0.000892   -247456.982035  56068.854826735 <br>
 0.001830     0.002073   -242728.953488   4191.606890370 <br>
 ...  <br>
 0.999653     0.000892   -175155.614024      2.592294889 <br>

Last column has the MC variance for ElnL, which should be the posterior SD*SD/ESS, i think.

If the third column (ElnL) has the difference of expected log likelihood between two models, the variance should be the sum of the variances over the two models (on the assumption that the MCMC runs are independent).
 
## R code for plotting
The c program calls the r code in the file tiger-contour-fit-plot.R, whihc has R code for making two plots: 
a contour plot (gp-likelihood against two gp parameters, sigma^2_f and lambda), 
a scatter plot of the observed and fitted expected log likelihood values against the inverse temperature \beta.  

You need to make sure that Rscript is on your path.  You may also have to edit the "setwd" line in the r code.
Please ignore if this doesn't work.

## References

Friel, N. and Pettitt, A. 2008. Marginal likelihood estimation via power posteriors. J. Roy. Statist. Soc. B, 70: 589–607.

Lartillot, N. and Philippe, H. 2006. Computing Bayes factors using thermodynamic integration. Syst. Biol., 55: 195–207.

Rannala, B. and Yang, Z. 2017. Efficient Bayesian species tree inference under the multispecies coalescent. Syst. Biol., 66: 823–842.

Thawornwattana, Y., Seixas, F. A., Yang, Z., and Mallet, J. 2023. Major patterns in the introgression history of heliconius butterflies.  eLife, 12: RP90656, DOI:10.7554/eLife.90656.
