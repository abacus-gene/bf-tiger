/* bf-tiger-original.c
   Bayes factor using Thermodynamic Integration with Gaussian-process Error Reduction (tiger)
   Ziheng YANG, July 2026
   Xiyun JIAO edit, Oct 1, 2026

   gcc -o bf-tiger-original -g -O3 bf-tiger-original.c tools.c -lm
   cl -O2 bf-tiger-original.c tools.c
   bf-tiger-original <DataFileName> <#quadrature points>
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#define Pi  3.1415926535897932384626433832795
#define square(a) ((a)*(a))
#define swap2(a,b,y) { y=a; a=b; b=y; }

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
int run_tiger(double x[2], double xb[2][2], double* logZ_D, double* vlogZ_D, double* logZ_C, double* vlogZ_C);
/* void output_plot(char* fitf, char* contourf, double xb[2][2]); */

/* static double gp_mu_hat_profile = 0.0; */

/* Unified Gaussian Process Global Structure */
struct GP_State {
   int K;                       /* Number of quadrature points */
   double mu, sf2, lambda;      /* GP parameters */
   double Vg, du_ref;           /* transformed MLE parameters */
   double* beta;                /* [K]: Quadrature nodes */
   double* w;                   /* [K]: Quadrature weights */
   double* g;                   /* [K]: MCMC expected log-likelihood */
   double* sigma2;              /* [K]: MCMC heteroscedastic variances */

   double* mat_K;               /* [K*K]: Process prior covariance matrix \hat{\mathcal{K}} */
   double* mat_C;               /* [K*K]: Process observation covariance matrix \hat{C} */
   double* mat_L;               /* [K*K]: Cholesky decomposition of \hat{C} */
   double* mu_post;             /* [K]: Latent posterior mean \mu_*(\beta) */
   double* diff;                /* [K]: g - \mu */
   double* Cinv_diff;           /* [K]: C^{-1} (g - \mu) */
   double* work;                /* [K*3]: work space[K] */
} gp;                           /* Globally accessible structure */

/* Utility function for the squared-exponential kernel */
static double sq_exp_kernel(double b1, double b2, double sf2, double lambda) {
   return sf2 * exp(-(b1 - b2) * (b1 - b2) / (2.0 * lambda * lambda));
}

void allocate_gp_global_structure(int K) {
   gp.K = K;
   gp.beta = (double*)malloc((K*K*3 + K*10) * sizeof(double));
   if (gp.beta == NULL) zerror("oom");
   gp.w = gp.beta + K;
   gp.g = gp.w + K;
   gp.sigma2 = gp.g + K;

   gp.mat_K = gp.sigma2 + K;
   gp.mat_L = gp.mat_K + K * K;
   gp.mat_C = gp.mat_L + K * K;
   gp.mu_post = gp.mat_C + K * K;
   gp.diff = gp.mu_post + K;
   gp.Cinv_diff = gp.diff + K;
   gp.work = gp.Cinv_diff + K;
}

static int chol_decomp_inplace(double *A, int n)
{
   int i, j, k;

   for (i = 0; i < n; i++) {
      for (j = 0; j <= i; j++) {
         double sum = A[i*n + j];

         for (k = 0; k < j; k++)
            sum -= A[i*n + k] * A[j*n + k];

         if (i == j) {
            if (sum <= 0.0 || !isfinite(sum))
               return -1;
            A[i*n + i] = sqrt(sum);
         }
         else {
            A[i*n + j] = sum / A[j*n + j];
         }
      }
   }

   for (i = 0; i < n; i++)
      for (j = i + 1; j < n; j++)
         A[i*n + j] = 0.0;

   return 0;
}

static void chol_solve_lower(double *L, double *b, double *x, int n)
{
   int i, j;
   double sum;

   /* solve L y = b; store y in x */
   for (i = 0; i < n; i++) {
      sum = b[i];
      for (j = 0; j < i; j++)
         sum -= L[i*n + j] * x[j];
      x[i] = sum / L[i*n + i];
   }

   /* solve L' x = y; overwrite x */
   for (i = n - 1; i >= 0; i--) {
      sum = x[i];
      for (j = i + 1; j < n; j++)
         sum -= L[j*n + i] * x[j];
      x[i] = sum / L[i*n + i];
   }
}

static int chol_solve_matrix_from_L(
   const double *L,     /* L: Cholesky factor, C = L L^T */
   const double *B,     /* B: right-hand side matrix, n x n */
   double *X,           /* output: X = C^{-1} B */
   double *Y,           /* workspace: n x n */
   int n
)
{
   int i, j, k;
   double sum;

   /* Step 1: solve L Y = B */
   for (j = 0; j < n; j++) {
      for (i = 0; i < n; i++) {
         sum = B[i*n + j];

         for (k = 0; k < i; k++)
            sum -= L[i*n + k] * Y[k*n + j];

         if (L[i*n + i] <= 0.0 || !isfinite(L[i*n + i]))
            return -1;

         Y[i*n + j] = sum / L[i*n + i];
      }
   }

   /* Step 2: solve L^T X = Y */
   for (j = 0; j < n; j++) {
      for (i = n - 1; i >= 0; i--) {
         sum = Y[i*n + j];

         for (k = i + 1; k < n; k++)
            sum -= L[k*n + i] * X[k*n + j];

         X[i*n + j] = sum / L[i*n + i];
      }
   }

   return 0;
}

/* Objective evaluation routine matched to the function pointer interface of ming2.
 * Calculates negative log-likelihood and updates tracking metrics within the global gp workspace.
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
         kv = sq_exp_kernel(gp.beta[i], gp.beta[j], gp.sf2, gp.lambda);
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

double reference_spacing(void)
{
   int i, j, K = gp.K;
   double tmp, dref = 0.0, *spacing = gp.work;

   for (i = 1; i < K; i++)
      spacing[i - 1] = gp.beta[i] - gp.beta[i - 1];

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

int run_tiger(double x[2], double xb[2][2], double* logZ_D, double* vlogZ_D, double* logZ_C, double* vlogZ_C)
{
   int K = gp.K, i, j;
   double lnL, meang;
   double * Kw=gp.work, *Cinv_Kw, wKw, rCinvR;
   double qCq, Q, z0, z1, *q, *Cinv_q;
   FILE* frub = zfopen("rub", "w");
   int debug = 0;

   noisy = (debug ? 9 : 2);
   MeanVar(gp.g, K, &meang, &gp.Vg);
   printf("mean_g = %20.6f var_g = %20.6f\n", meang, gp.Vg);

   /* stationary GP on beta */
   printf("\nStationary GP on beta\n");
   gp.du_ref = reference_spacing();
   printf("du_ref = %12.6f\n", gp.du_ref);
   lnL = get_MLE_refresh_posterior_mean("Pilot GP", x, xb, frub);   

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
   printf("  wKw    = %20.6f\n  rCinvR = %20.6f\n  vlogZD = %20.6f\n", wKw, rCinvR, *vlogZ_D);

   /* Continuous TIGER */
   q = gp.diff; 
   for (i = 0; i < K; i++) {
      z0 = -gp.beta[i] / gp.lambda;
      z1 = (1.0 - gp.beta[i]) / gp.lambda;
      q[i] = gp.sf2 * sqrt(2.0 * Pi) * gp.lambda * (CDFNormal(z1) - CDFNormal(z0));
   }

   /* logZ = mu + q^T C^{-1}(g-mu) */   
   *logZ_C = gp.mu + innerp(q, gp.Cinv_diff, K);
   
   /* C^{-1} q */
   Cinv_q = gp.Cinv_diff;
   if (Choleskyback(gp.mat_L, q, Cinv_q, K) != 0)
      zerror("Choleskyback failed for C^{-1} q");
   qCq = innerp(q, Cinv_q, K);

   /* Q = \int_0^1\int_0^1 k(beta,beta') d beta d beta'
      = 2 sf2 [
          lambda*sqrt(2*pi)*(Phi(1/lambda)-0.5)
          - lambda^2*(1-exp(-1/(2lambda^2)))
        ]
   */
   Q = 2.0 * gp.sf2 * (gp.lambda * sqrt(2.0 * Pi) * (CDFNormal(1.0 / gp.lambda) - 0.5)
         - gp.lambda * gp.lambda * (1.0 - exp(-0.5 / (gp.lambda * gp.lambda))));
   *vlogZ_C = Q - qCq;
   printf("  Q      = %20.6f\n     qCq = %20.6f\n  vlogZC = %20.6f\n", Q, qCq, *vlogZ_C);

   free(frub);
   return 0;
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
   double x[2] = { 1, 2 }, logZ_D, vlogZ_D, logZ_C, vlogZ_C, logZ_TI = 0.0, vlogZ_TI = 0.0;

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
   
   /* Run TIGER on the original scale */
   run_tiger(x, xb, &logZ_D, &vlogZ_D, &logZ_C, &vlogZ_C);
   printf("\nTIGER on original scale:\n");
   printf("logZ_tiger_discrete:   %16.6f +- %11.6f\n", logZ_D, sqrt(vlogZ_D));
   printf("logZ_tiger_continuous: %16.6f +- %11.6f\n", logZ_C, sqrt(vlogZ_C));
   printf("logZ_TI:               %16.6f +- %11.6f\n", logZ_TI, sqrt(vlogZ_TI));
   if (K == 16) printf("true lnM: -153.7544\n");
   free(gp.beta);
   return (0);
}
