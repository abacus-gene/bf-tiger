#setwd("D:/home/A/0ngoing/bpp-bayesfactor/bf-tiger/src/");
pdf("tiger-plots.pdf", width=6, height=3);
par(mfrow=c(1,2));
par(mar = c(4.5, 4.5, 0.5, 0.75), cex=0.5);
#par(mar = c(4.5, 4.5, 0.5, 0.75), cex.lab=0.5, cex.axis=0.5);

### plot contour of GP log likelihood against sf2 and lambda
data <- read.table("tiger-tmp-contour.txt", header = TRUE)
ln_sf2_Vg    <- sort(unique(data$ln_sf2_Vg))
ln_lambda <- sort(unique(data$ln_lambda_du_ref))
z <- xtabs(lnL ~ ln_sf2_Vg + ln_lambda_du_ref, data = data);
#print(z)
#ln_sf2_Vg  ln_lambda_du_ref

contour(x = ln_lambda, y = ln_sf2_Vg, z = t(z), nlevels = 20,
        xlab = expression(log(sigma[f]^2/V[g])),
        ylab = expression(log(lambda/du[ref])), 
		  col = "blue", cex=0.25, xaxs="i", yaxs="i")

### plot of observed and fitted ElnL
data = read.table("tiger-tmp-fit.txt", header=TRUE);
beta=data$beta;
w=data$weight;
ElnL=data$ElnL;
mu_post=data$mu_post;

plot(x=beta, y=ElnL, type="b", col="blue", cex=0.5, xlim=c(0,1), xaxs="i", yaxs="i");
points(x=beta, y=mu_post, pch=3, col="red", cex=0.125);
abline(h=0, lty=3, cex=0.25);

dev.off();
