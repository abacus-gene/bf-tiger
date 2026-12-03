/* bf-tiger.c
* Ziheng Notes: the discrete version using the arc-length transform is working, but the 
* code for the continuous version is incorrect and should be removed. 
* q and Q do not have closed forms under this transform.
* 
   Bayes factor using Thermodynamic integration with Gaussian-process 
   estimation and regression (tiger)

   Arc-length adaptive Gaussian-process covariance.

   gcc -o bf-tiger -g -O3 bf-tiger.c tools.c -lm
   cl -O2 bf-tiger.c tools.c
   bf-tiger <DataFileName>
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#define Pi  3.1415926535897932384626433832795
#define square(a) ((a)*(a))
#define swap2(a,b,y) { y=a; a=b; b=y; }

/* External functions from tools.c */
extern int noisy;
extern FILE* zfopen(char* filename, char* mode);
extern void SetSeed(int seed, int PrintSeed);
extern void zerror(const char* format, ...);
extern double rndu(void);
extern double sum(double x[], int n);
extern int matout(FILE* fout, double x[], int n, int m);
extern int matout2(FILE* fout, double x[], int n, int m, int wid, int deci, int lower);
extern int CholeskyDecomp(double A[], int n, double L[]);
extern int Choleskyback(double L[], double b[], double x[], int n);
extern int matby(double A[], double B[], double C[], int m, int n, int k);
extern double innerp(double x[], double y[], int n);
extern int MeanVar(double x[], int n, double* m, double* v);
extern double CDFNormal(double x);

extern int ming2(FILE* fout, double* f, double(*fun)(double x[], int n),
                 int(*dfun)(double x[], double* f, double dx[], int n),
                 double x[], double xb[][2], double space[], double e, int n);

double get_MLE_refresh_posterior_mean(char* jobflag, double x[2], double xb[2][2], FILE* frub);
int run_tiger(double x[2], double xb[2][2], double* logZ_D, double* vlogZ_D);
void output_plot(char* fitf, char* contourf, double xb[2][2]);

/* Unified Gaussian Process Global Structure */
struct GP_State {
   int K;                       /* Number of quadrature points */
   double mu, sf2, lambda;      /* GP parameters */
   double ARC_c, Vg, du_ref;     /* arclength c, Vg=V(g_k) */

   double* beta;                /* [K]: Quadrature nodes */
   double* u;                   /* [K]: ARC-LENGTH transformed nodes */
   double* w;                   /* [K]: Quadrature weights */
   double* g;                   /* [K]: MCMC expected log-likelihood */
   double* sigma2;              /* [K]: MCMC heteroscedastic variances */

   double* mat_K;               /* [K*K]: Process prior covariance */
   double* mat_C;               /* [K*K]: Process observation covariance */
   double* mat_L;               /* [K*K]: Cholesky factor, C = L L' */
   double* mu_post;
   double* gprime;              /* [K]: Pilot GP derivative */
   double* diff;                /* [K]: g - mu */
   double* Cinv_diff;           /* [K]: C^{-1}(g-mu) */

   double* work;                /* Working space */
} gp;


/* Allocate all GP arrays in one block. */
void allocate_gp_global_structure(int K)
{
   gp.K = K;
   /*
      beta[K]
      u[K]
      w[K]
      g[K]
      sigma2[K]
      mat_K[K*K]
      mat_C[K*K]
      mat_L[K*K]
      mu_post[K]
      gprime[K]
      diff[K]
      Cinv_diff[K]
      work[3*K]
   */
   gp.beta = (double*)malloc((3 * K * K + 12 * K) * sizeof(double));
   if (gp.beta == NULL)
      zerror("oom");

   gp.u = gp.beta + K;
   gp.w = gp.u + K;
   gp.g = gp.w + K;
   gp.sigma2 = gp.g + K;
   gp.mat_K = gp.sigma2 + K;
   gp.mat_C = gp.mat_K + K * K;
   gp.mat_L = gp.mat_C + K * K;
   gp.mu_post = gp.mat_L + K * K;
   gp.gprime = gp.mu_post + K;
   gp.diff = gp.gprime + K;
   gp.Cinv_diff = gp.diff + K;
   gp.work = gp.Cinv_diff + K;
}

/* Squared-exponential kernel. */
static double sq_exp_kernel(double b1, double b2, double sf2, double lambda)
{
   double z = (b1 - b2) / lambda;
   return sf2 * exp(-z*z/2);
}

/* Objective function is negative log likelihood.
 *  ARC-LENGTH:
 *  The global vector gp.u contains the coordinates used by the GP.  
 *  During the pilot fit gp.u = gp.beta.
 *  During the final fit gp.u contains the arc-length transformed coordinates.
*/
double log_like_gp_profile(double x[], int np)
{
   int K = gp.K, i, j;
   double quad_form = 0.0, kv, logdet, lnLK;
   double sumC1 = 0.0, sumCg = 0.0;
   double* Cinv_1 = gp.work;
   double* Cinv_g = gp.Cinv_diff;
   int status;

   gp.sf2 = gp.Vg * exp(x[0]);
   gp.lambda = gp.du_ref * exp(x[1]);

   if (!isfinite(gp.sf2) || !isfinite(gp.lambda) || gp.sf2 <= 0.0 || gp.lambda <= 0.0)
      return 1e300;
   /*
      Construct covariance matrices.
      mat_K = process covariance K
      mat_C = observation covariance C = K + Sigma
   */
   for (i = 0; i < K; i++) {
      for (j = 0; j <= i; j++) {
         kv = sq_exp_kernel(gp.u[i], gp.u[j], gp.sf2, gp.lambda);
         gp.mat_K[i * K + j] = kv;
         gp.mat_C[i * K + j] = kv;
         if (i == j) 
            gp.mat_C[i * K + j] += gp.sigma2[i];
         else {
            gp.mat_K[j * K + i] = gp.mat_K[i * K + j];
            gp.mat_C[j * K + i] = gp.mat_C[i * K + j];
         }
      }
   }

   /* Cholesky decomposition: C = L L'
      mat_C is preserved; mat_L contains L.
   */
   status = CholeskyDecomp(gp.mat_C, K, gp.mat_L);
   if (status != 0) return 1e300;
   /* log |C| = 2 sum_i log(L_ii) */
   logdet = 0.0;
   for (i = 0; i < K; i++) {
      double lii = gp.mat_L[i * K + i];
      if (!(lii > 0.0) || !isfinite(lii)) return 1e300;
      logdet += 2.0 * log(lii);
   }
   /* Profile MLE of the constant mean:
          mu = (1' C^{-1} g) / (1' C^{-1} 1)
      Solve
          C C^{-1}1 = 1
          C C^{-1}g = g
      using the Cholesky factor.
   */
   for (i = 0; i < K; i++) gp.work[i] = 1.0;
   status = Choleskyback(gp.mat_L, gp.work, Cinv_1, K);
   if (status != 0) return 1e300;
   status = Choleskyback(gp.mat_L, gp.g, Cinv_g, K);
   if (status != 0) return 1e300;
   for (i = 0; i < K; i++) {
      sumC1 += Cinv_1[i];
      sumCg += Cinv_g[i];
   }
   gp.mu = sumCg / sumC1;
   for (i = 0; i < K; i++)
      gp.diff[i] = gp.g[i] - gp.mu;

   /* Cinv_diff = C^{-1}(g-mu) */
   status = Choleskyback(gp.mat_L, gp.diff, gp.Cinv_diff, K);
   if (status != 0) return 1e300;
   /* quadratic form: (g-mu)' C^{-1} (g-mu) */
   quad_form = innerp(gp.diff, gp.Cinv_diff, K);
   if (!isfinite(quad_form) || !isfinite(logdet))
      return 1e300;
   lnLK = (quad_form + logdet)/2.0 + (K > 20 ? K : K * K / 2.0);
   if (lnLK < 0)
      zerror("lnLK = %12.6g < 0, so the clever idea doesn't work..\n", lnLK);
   return log(lnLK);
}

/* call ming2 a few times to get the MLE, calculate the GP posterior mean at the quadrature nodes. */
double get_MLE_refresh_posterior_mean(char* jobflag, double x[2], double xb[2][2], FILE*frub)
{
   int ming_rounds = 5, i, j, K = gp.K;
   double xbest[2], lnLbest = 1e300, lnLK, lnL, e = 5e-6, space[16000];

   for (j = 0; j < ming_rounds; j++) {
      x[0] = 1 - 2 * rndu();   x[1] = 1 - 2 * rndu();
      ming2(frub, &lnLK, log_like_gp_profile, NULL, x, xb, space, e, 2);
      if (lnLbest > lnLK) {
         lnLbest = lnLK;  xbest[0] = x[0];  xbest[1] = x[1];
      }
   }
   x[0] = xbest[0];  x[1] = xbest[1];
   lnLK = log_like_gp_profile(x, 2);
   lnL = exp(lnLK) - (K > 20 ? K : K*K/2.0);

   for (i = 0; i < K; i++) {
      gp.mu_post[i] = gp.mu;
      for (j = 0; j < K; j++)
         gp.mu_post[i] += gp.mat_K[i * K + j] * gp.Cinv_diff[j];
   }
   if (jobflag) {
      printf("\n%s MLE:\n", jobflag);
      printf("  mu     = %20.6f\n", gp.mu);
      printf("  sf2    = %20.6f (x[0] = %9.6f)\n", gp.sf2, x[0]);
      printf("  lambda = %20.6f (x[1] = %9.6f)\n", gp.lambda, x[1]);
      printf("  lnL    = %20.6f (lnLK = %9.6f)\n", lnL, lnLK);
   }
   return(lnL);
}

/* ARC-LENGTH: Analytical derivative of the pilot GP posterior mean.
 * For the squared-exponential kernel,
 *    dk(beta,beta_i)/dbeta = -(beta-beta_i)/lambda^2 * k(beta,beta_i).
 * Therefore,
 *    mu'(beta) = -sum_i alpha_i (beta-beta_i)/lambda^2 k(beta,beta_i),
 * where
 *    alpha = C^{-1}(g-mu).
*/

void calculate_pilot_derivative(double sf2, double lambda)
{
   int i, j, K = gp.K;
   double d, kv;

   for (i = 0; i < K; i++) {
      gp.gprime[i] = 0.0;
      for (j = 0; j < K; j++) {
         d = gp.beta[i] - gp.beta[j];
         kv = sq_exp_kernel(gp.beta[i], gp.beta[j], sf2, lambda);
         gp.gprime[i] += -gp.Cinv_diff[j] * d / (lambda * lambda) * kv;
      }
   }
}

/* ARC-LENGTH: Construct a scaled arc-length coordinate.
 *
 * Only differences in u matter to the stationary GP, so we set u[0] = 0 and 
 * accumulate the trapezoidal arc length between successive quadrature nodes.
 * The beta values are assumed to be in increasing order.
*/
double reference_spacing(void)
{
   int i, j, K = gp.K;
   double tmp, dref = 0.0, *spacing = gp.work;

   for (i = 1; i < K; i++)
      spacing[i - 1] = gp.u[i] - gp.u[i - 1];

   for (i = 0; i < K - 1; i++)
      for (j = i + 1; j < K - 1; j++)
         if (spacing[j] < spacing[i])
            swap2(spacing[i], spacing[j], tmp);

   if (K > 1) {
      if ((K - 1) % 2)  dref = spacing[(K - 1) / 2];
      else              dref = 0.5 * (spacing[(K-1)/2-1] + spacing[(K-1)/2]);
   }
   return dref;
}

void construct_arc_length(double c)
{
   int debug=0, i, K = gp.K;
   double db, f0, f1;

   gp.u[0] = 0;
   for (i = 1; i < K; i++) {
      db = gp.beta[i] - gp.beta[i - 1];
      f0 = sqrt(1.0 + c * square(gp.gprime[i - 1]));
      f1 = sqrt(1.0 + c * square(gp.gprime[i]));
      gp.u[i] = gp.u[i - 1] + 0.5 * db * (f0 + f1);
   }
   printf("\nArc-length transformation:\n  c = %12.6g\n", c);

   if (debug && K < 20)
      for (i = 0; i < K; i++)
         printf("  beta = %12.6f  gprime = %14.6f  u = %14.6f\n", gp.beta[i], gp.gprime[i], gp.u[i]);
}

/* Run TIGER algorithm:
 *  1. Fit ordinary stationary GP on beta.
 *  2. Calculate analytical derivative of its posterior mean.
 *  3. Construct arc-length coordinate u(beta).
 *  4. Refit GP using u(beta).
 *  5. Calculate discrete TIGER estimate from the final GP.
*/
int run_tiger(double x[2], double xb[2][2], double* logZ_D, double* vlogZ_D)
{
   int K = gp.K, i, j;
   double lnL, meang;
   double * Kw=gp.work, *Cinv_Kw, wKw, rCinvR, uprime, lambda_eff, db, du, lambda_du;
   FILE* frub = zfopen("rub", "w");
   int debug = 0;

   noisy = (debug ? 9 : 2);
   MeanVar(gp.g, K, &meang, &gp.Vg);
   printf("mean_g = %20.6f var_g = %20.6f\n", meang, gp.Vg);

   /* STAGE 1: pilot stationary GP */
   printf("\nStage 1: pilot stationary GP\n");
   /* During the pilot fit, use the original beta coordinates. */
   for (i = 0; i < K; i++)
      gp.u[i] = gp.beta[i];
   gp.du_ref = reference_spacing();
   printf("du_ref = %12.6f\n", gp.du_ref);
   lnL = get_MLE_refresh_posterior_mean("Pilot GP", x, xb, frub);

   /* STAGE 2: calculate pilot derivative */
   calculate_pilot_derivative(gp.sf2, gp.lambda);

   /* STAGE 3: construct arc-length coordincates 
    * Use c = 1/Var(g) by default.
    * This makes c * g'(beta)^2 dimensionless and puts the vertical variation on approximately
    * the same scale as beta.
    * ARC_C can be changed externally if desired.
    * It is a scaled arc-length transformation, rather than the arc length.
   */
   gp.ARC_c = (gp.Vg > 0 ? 1 / gp.Vg : 0);
   construct_arc_length(gp.ARC_c);
   gp.du_ref = reference_spacing();
   x[1] = log(gp.lambda / gp.du_ref);  /* x[0] x[1] are used as initial values for ming2 */

   /* STAGE 4: refit GP on arc-length coordincates */
   printf("\nStage 4: arc-length GP\n");
   /* Get MLE & refresh covariance matrices and posterior quantities at the final optimum. */
   lnL = get_MLE_refresh_posterior_mean("Final arc-length GP", x, xb, frub);
   if (K < 20)
      printf("%12s %14s %14s %14s %14s %14s %14s\n", "beta", "gprime", "uprime", "lambda_eff", "lambda_eff/db", "du", "lambda/du");
   for (i = 0; i < K; i++) {
      uprime = sqrt(1.0 + gp.ARC_c * square(gp.gprime[i]));
      if (i == 0) {
         db = gp.beta[1] - gp.beta[0];
         du = gp.u[1] - gp.u[0];
      }
      else {
         db = gp.beta[i] - gp.beta[i - 1];
         du = gp.u[i] - gp.u[i - 1];
      }
      lambda_eff = gp.lambda / uprime;
      lambda_du = gp.lambda / du;
      if (K < 20)
         printf("%12.6f %14.6f %14.6f %14.6f %14.6f %14.6f %14.6f\n", gp.beta[i], gp.gprime[i], uprime, lambda_eff, lambda_eff / db, du, lambda_du);
   }

   /* DISCRETE TIGER */
   *logZ_D = innerp(gp.w, gp.mu_post, K);
   for (i = 0; i < K; i++) {      
      for (j = 0, Kw[i] = 0.0; j < K; j++)
         Kw[i] += gp.mat_K[i * K + j] * gp.w[j];
   }
   /* w' K w */
   wKw = innerp(gp.w, Kw, K);

   Cinv_Kw = gp.Cinv_diff;   /* reuse this vector */
   /* Solve     C x = Kw
      so that   x = C^{-1} Kw.
   */
   if (Choleskyback(gp.mat_L, Kw, Cinv_Kw, K) != 0)
      zerror("Choleskyback failed for C^{-1} Kw");
   /*  (Kw)' C^{-1} (Kw)  */
   rCinvR = innerp(Kw, Cinv_Kw, K);
   *vlogZ_D = wKw - rCinvR;
   printf("wKw    = %20.6f\nrCinvR = %20.6f\nvlogZD = %20.6f\n", wKw, rCinvR, *vlogZ_D);

   fclose(frub);
   return 0;
}

/* log-likelihood contour plot. */
void tiger_contour(char* outf, double xb[2][2])
{
   char* pnames[2] = { "ln_sf2_Vg", "ln_lambda_du_ref" };
   int nbin[2] = { 30, 40 }, i, j;
   double x[2], lnL;

   FILE* fout = zfopen(outf, "w");
   printf("generating data for lnL contour plot, lnL(%s, %s) in %s\n", pnames[0], pnames[1], outf);
   fprintf(fout, "%s\t%s\tlnL\tmu\n", pnames[0], pnames[1]);
   for (i = 0; i <= nbin[0]; i++) {
      for (j = 0; j <= nbin[1]; j++) {
         x[0] = xb[0][0] + (xb[0][1] - xb[0][0]) / nbin[0] * i;
         x[1] = xb[1][0] + (xb[1][1] - xb[1][0]) / nbin[1] * j;
         lnL = log_like_gp_profile(x, 2);
         fprintf(fout, "%.6f\t%.6f\t%.4f\t%.4f\n", x[0], x[1], lnL, gp.mu);
      }
   }
   fclose(fout);
}

void output_plot(char* fitf, char* contourf, double xb[2][2])
{
   int k, K = gp.K;
   FILE* ffit;

   tiger_contour(contourf, xb);
   ffit = zfopen(fitf, "w");
   fprintf(ffit, "beta\tu\tweight\tElnL\tgprime\tmu_post\n");
   for (k = 0; k < K; k++) {
      fprintf(ffit, "%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n",
              gp.beta[k], gp.u[k], gp.w[k], gp.g[k], gp.gprime[k], gp.mu_post[k]);
   }
   fclose(ffit);
   system("Rscript tiger-contour-fit-plot.R");
}

int main(int argc, char* argv[])
{
   FILE* fout, * fdata = NULL;
   char outf[2048] = "out.txt", line[32000];
   //char dataf[2048] = "lizards-UDI-ho-summary.txt";
   char dataf[2048] = "lizards-ho-diff.txt";
   //char dataf[2048] = "ti-normal-new.txt";
   int K = 64, j, k;
   double xb[2][2] = { {-8,8}, {-5,5} };
   double x[2] = { 1, 2 }, logZ_D, vlogZ_D, logZ_TI = 0.0, vlogZ_TI = 0.0;

   printf("Usage:\n\tbf-tiger <datafiename> <#quadrature points>\n\n");

   SetSeed(-1, 1);
   if (argc >= 2) strcpy(dataf, argv[1]);
   if (argc >= 3) gp.K = K = atoi(argv[2]);

   fdata = zfopen(dataf, "r");
   fout = zfopen(outf, "w");
   fgets(line, sizeof(line), fdata);
   printf("reading data from %s...\nheader: %s\n", dataf, line);
   allocate_gp_global_structure(K);
   if (K < 20) printf("%12s %12s %16s %12s\n\n", "beta", "w", "ElnL", "varElnL");
   for (k = 0; k < K; k++) {
      j = fscanf(fdata, "%lf%lf%lf%lf", &gp.beta[k], &gp.w[k], &gp.g[k], &gp.sigma2[k]);
      if (j != 4)
         zerror("\ndata file error while reading point %d: each line should have 4 values..\n", k + 1);

      if (K < 20) printf("%12.6f %12.6f %16.6f %16.9f\n", gp.beta[k], gp.w[k], gp.g[k], gp.sigma2[k]);
   }
   printf("\nsum of weights = 1 = %12.6f\n", sum(gp.w, K));
   if (fabs(1 - sum(gp.w, K)) > 1e-5) zerror("sum w != 1");

   /* Original quadrature-based TI. */
   for (k = 0; k < K; k++) {
      logZ_TI += gp.w[k] * gp.g[k];
      vlogZ_TI += square(gp.w[k]) * gp.sigma2[k];
   }
   /* Run two-stage arc-length TIGER. */
   run_tiger(x, xb, &logZ_D, &vlogZ_D);
   printf("\nArc-length TIGER:\n");
   printf("logZ_tiger: %20.6f +- %11.6f\n", logZ_D, sqrt(vlogZ_D));
   printf("logZ-TI:    %20.6f +- %11.6f\n", logZ_TI, sqrt(vlogZ_TI));
   if (K == 16) printf("true lnM: -153.7544\n");
   printf("\nUsing tiger-contour-fit-plot.R to make plots, --> tiger-plots.pdf\n");
   output_plot("tiger-tmp-fit.txt", "tiger-tmp-contour.txt", xb);
   free(gp.beta); 
   return (0);
}
