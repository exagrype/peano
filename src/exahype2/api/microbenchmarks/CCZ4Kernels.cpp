#include <algorithm>
#include <cmath>

extern "C"{
extern double CCZ4e = 0.0;
extern double CCZ4GLMc = 0.0;
extern double CCZ4GLMd = 0.0;

void maxEigenvalueStateless(
        const double* const Q,
        double* x,
        int                 normal,
        double*             maxEigenvalue
) {
  const double np = 1.0;
  const double qmin = std::fmin(std::fmin(Q[0],Q[3]),Q[5]);
  const double alpha = std::fmax(1.0, Q[16]) * std::fmax(1.0, pow(Q[24],1.0/np))/std::sqrt(qmin);

  constexpr double sqrtwo = 1.4142135623730951;
  const double tempA = alpha * std::fmax(std::fmax(sqrtwo, CCZ4e), std::fmax(CCZ4GLMc/alpha, CCZ4GLMd/alpha));
  const double tempB = Q[17+normal];//DOT_PRODUCT(Q(18:20),nv(:))
  maxEigenvalue[0] = std::fmax(std::fmax(1.0, std::fabs(-tempA-tempB)), std::fabs(tempA-tempB));
}

extern int CCZ4LapseType = 0;
extern double CCZ4c = 0.0;
extern double CCZ4f = 0.0;
extern int CCZ4b = 0;
extern int CCZ4s = 0;
extern double CCZ4itau = 0.0;
extern double CCZ4eta = 0.0;
extern double CCZ4k1 = 0.0;
extern double CCZ4k2 = 0.0;
extern double CCZ4k3 = 0.0;
extern double CCZ4k = 0.0;
extern bool SecondOrder = false;

void volumetricSourceStateless(
  const double* const Q, 
  double* x,
  double t,
  double* S
      
      )
{
  double* Saux = S + 25;
  const double* Qaux = Q + 25;
    // Vacuum CCZ4: 58 entries, with symmetric tensor contractions.
    // 1 in the first-order formulation: enables the advection terms which are
    // written in the secondary entries, and the trace constraint terms of Ghat.
    int CCZ4FO = SecondOrder ? 0 : 1;

    // Preserve the upstream lapse floor and alpha (not log(alpha)) variables.
    const double alpha = std::fmax(1e-4,Q[16]);

    // Match CCZ4PlusScalarKernels: 0 = harmonic, 1 = 1+log,
    // all other values disable the slicing driver (advection is retained).
    double ga  = 0.0;
    double gaa = 0.0;
    if (CCZ4LapseType == 0)
    {
      ga = 1.0;
    }
    else if (CCZ4LapseType == 1)
    {
      ga  =  2./alpha;
      gaa = -ga/alpha;
    }

    const double np = 1.0;
    const int CCZ4Sa = 0;
    const int CCZ4Sp = 0;

    const double g_cov[3][3] = { {Q[0], Q[1], Q[2]},
                                 {Q[1], Q[3], Q[4]},
                                 {Q[2], Q[4], Q[5]} };
    const double det = Q[0]*Q[3]*Q[5] - Q[0]*Q[4]*Q[4] - Q[1]*Q[1]*Q[5] + 2*Q[1]*Q[2]*Q[4] - Q[2]*Q[2]*Q[3];
    const double invdet = 1./det;
    const double g_contr_12 = -( Q[1]*Q[5]-Q[2]*Q[4])*invdet;
    const double g_contr_13 = -(-Q[1]*Q[4]+Q[2]*Q[3])*invdet;
    const double g_contr_23 = -( Q[0]*Q[4]-Q[2]*Q[1])*invdet;
    const double g_contr[3][3] = {{(Q[3]*Q[5]-Q[4]*Q[4])*invdet, g_contr_12, g_contr_13},
                                  {g_contr_12, (Q[0]*Q[5]-Q[2]*Q[2])*invdet, g_contr_23},
                                  {g_contr_13, g_contr_23, (Q[0]*Q[3]-Q[1]*Q[1])*invdet}};

    double Aex[3][3] = { {Q[6], Q[7], Q[8]},
                         {Q[7], Q[9], Q[10]},
                         {Q[8], Q[10], Q[11]} };

    const double trAex = g_contr[0][0] * Aex[0][0]
                       + g_contr[1][1] * Aex[1][1]
                       + g_contr[2][2] * Aex[2][2]
                       + 2.0 * ( g_contr[0][1] * Aex[0][1]
                               + g_contr[0][2] * Aex[0][2]
                               + g_contr[1][2] * Aex[1][2] );

    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        Aex[i][j] -= 1./3. * trAex * g_cov[i][j];
        Aex[j][i] = Aex[i][j];
    }

    double Amix[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) Amix[i][j] = 0.0;
    for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
    for (int u = 0; u < 3; u++) Amix[i][j] += g_contr[i][u] * Aex[u][j];

    double Aup[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) Aup[i][j] = 0.0;
    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        for (int u = 0; u < 3; u++) Aup[i][j] += g_contr[i][u] * Amix[j][u];
        Aup[j][i] = Aup[i][j];
    }

    const double Theta = Q[12];

    const double DD[3][3][3] = {{ {Qaux[12], Qaux[13], Qaux[14]},
                                  {Qaux[13], Qaux[15], Qaux[16]},
                                  {Qaux[14], Qaux[16], Qaux[17]} },
                                { {Qaux[18], Qaux[19], Qaux[20]},
                                  {Qaux[19], Qaux[21], Qaux[22]},
                                  {Qaux[20], Qaux[22], Qaux[23]} },
                                { {Qaux[24], Qaux[25], Qaux[26]},
                                  {Qaux[25], Qaux[27], Qaux[28]},
                                  {Qaux[26], Qaux[28], Qaux[29]} }};

    double DDup[3][3][3];
    for (int k = 0; k < 3; k++)
    for (int m = 0; m < 3; m++)
    for (int l = 0; l < 3; l++) DDup[k][m][l] = 0.0;
    for (int k = 0; k < 3; k++)
    for (int m = 0; m < 3; m++)
    for (int l = m; l < 3; l++)
    {
        for (int n = 0; n < 3; n++)
        for (int j = 0; j < 3; j++) DDup[k][m][l] += g_contr[m][n] * g_contr[l][j] * DD[k][n][j];

    }

    const double phi = std::fmax(1e-2,pow(Q[24],(1.0/np)));
    const double phi2 = phi*phi;
    const double chi = pow(phi,np);

    const double PP[3] = {Qaux[30], Qaux[31], Qaux[32]};

    double Christoffel_tilde_down[3][3][3];
    double Christoffel_tilde[3][3][3];
    for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
    for (int k = 0; k < 3; k++) {
        Christoffel_tilde_down[i][j][k] = 0.0;
        Christoffel_tilde[i][j][k] = 0.0;
    }

    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        for (int k = 0; k < 3; k++)
        {
            Christoffel_tilde_down[k][i][j] = DD[i][j][k] + DD[j][i][k] - DD[k][i][j];
            Christoffel_tilde_down[k][j][i] = Christoffel_tilde_down[k][i][j];
        }
        for (int k = 0; k < 3; k++)
        {
            for (int l = 0; l < 3; l++) Christoffel_tilde[i][j][k] += g_contr[k][l] * Christoffel_tilde_down[l][i][j];
            Christoffel_tilde[j][i][k] = Christoffel_tilde[i][j][k];
        }
    }

    double Gtilde[3];
    for (int i = 0; i < 3; i++) Gtilde[i] = 0.0;
    for (int i = 0; i < 3; i++)
    {
        Gtilde[i] = g_contr[0][0] * Christoffel_tilde[0][0][i]
                  + g_contr[1][1] * Christoffel_tilde[1][1][i]
                  + g_contr[2][2] * Christoffel_tilde[2][2][i]
                  + 2.0 * ( g_contr[0][1] * Christoffel_tilde[0][1][i]
                          + g_contr[0][2] * Christoffel_tilde[0][2][i]
                          + g_contr[1][2] * Christoffel_tilde[1][2][i] );
    }

    const double Ghat[3] = {Q[13], Q[14], Q[15]};

    double DeltaGamma[3];
    for (int i = 0; i < 3; i++) DeltaGamma[i] = Ghat[i] - Gtilde[i];

    double Zup[3];
    for (int i = 0; i < 3; i++) Zup[i] = 0.5 * phi2 * DeltaGamma[i];

    const double PPdotPP = g_contr[0][0] * PP[0] * PP[0]
                         + g_contr[1][1] * PP[1] * PP[1]
                         + g_contr[2][2] * PP[2] * PP[2]
                         + 2.0 * ( g_contr[0][1] * PP[0] * PP[1]
                                 + g_contr[0][2] * PP[0] * PP[2]
                                 + g_contr[1][2] * PP[1] * PP[2] );

    double PPdotGtilde = 0;
    for (int k = 0; k < 3; k++) PPdotGtilde += PP[k] * Gtilde[k];

    const double AA[3] = {Qaux[0], Qaux[1], Qaux[2]};

    double AAdotPP = 0.0;
    for (int k = 0; k < 3; k++)
    for (int l = 0; l < 3; l++) AAdotPP += g_contr[k][l] * AA[k] * PP[l];

    const double Va = (CCZ4Sa == 0) ? 1.0 : alpha;
    const double Vp = (CCZ4Sp == 0) ? 1.0/np/chi : 1.0;

    double Riccihat[3][3];
    const double Vp2 = Vp * Vp;
    const double Riccihatfactor1 = CCZ4Sp - (np - 1.0) * Vp2;
    const double Riccihatfactor2 = CCZ4Sp - (np + 1.0) * Vp2;

    for (int i = 0; i < 3; i++)

    for (int j = i; j < 3; j++)
    {
        double temp1=0, temp2=0, temp3=0, temp4=0;
        for (int k = 0; k < 3; k++)
        {
            temp1 += Ghat[k] * DD[k][i][j];
            temp2 += PP[k] * Christoffel_tilde[i][j][k];
            temp3 += DeltaGamma[k] * ( g_cov[i][k] * PP[j]
                                     + g_cov[j][k] * PP[i]
                                     - g_cov[i][j] * PP[k] );
            for (int l = 0; l < 3; l++)
            for (int m = 0; m < 3; m++)
            {
                temp4 += g_contr[l][m] * ( Christoffel_tilde[l][i][k] * Christoffel_tilde_down[j][k][m]
                                         + Christoffel_tilde[l][j][k] * Christoffel_tilde_down[i][k][m]
                                         + Christoffel_tilde[i][m][k] * Christoffel_tilde_down[k][l][j] );
            }
        }
        Riccihat[i][j] = Riccihatfactor1 * PP[i] * PP[j]
                       + temp1 - Vp * temp2 + Vp * temp3 + temp4
                       + (Riccihatfactor2 * PPdotPP - Vp * PPdotGtilde) * g_cov[i][j];
        Riccihat[j][i] = Riccihat[i][j];
    }

    double trRiccihat = g_contr[0][0] * Riccihat[0][0]
                      + g_contr[1][1] * Riccihat[1][1]
                      + g_contr[2][2] * Riccihat[2][2]
                      + 2.0 * ( g_contr[0][1] * Riccihat[0][1]
                              + g_contr[0][2] * Riccihat[0][2]
                              + g_contr[1][2] * Riccihat[1][2] );
    double TrRiccihat = phi2 * trRiccihat;

    double DDalpha[3][3];

    for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) DDalpha[i][j] = 0.0;

    for (int i = 0; i < 3; i++)

    for (int j = i; j < 3; j++)
    {

        double temp = 0;
        for (int k = 0; k < 3; k++) temp += Christoffel_tilde[i][j][k] * AA[k];
        DDalpha[i][j] = Va * Vp * (PP[i] * AA[j] + PP[j] * AA[i] - AAdotPP * g_cov[i][j])
                      + CCZ4Sa * alpha * AA[i] * AA[j]
                      - Va * temp;
        DDalpha[j][i] = DDalpha[i][j];

    }

    double trDDalpha = g_contr[0][0] * DDalpha[0][0]
                     + g_contr[1][1] * DDalpha[1][1]
                     + g_contr[2][2] * DDalpha[2][2]
                     + 2.0 * ( g_contr[0][1] * DDalpha[0][1]
                             + g_contr[0][2] * DDalpha[0][2]
                             + g_contr[1][2] * DDalpha[1][2] );
    double TrDDalpha = phi2 * trDDalpha;

    double SecondOrderTerms[3][3];

    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        SecondOrderTerms[i][j] = alpha * Riccihat[i][j] - DDalpha[i][j];
        SecondOrderTerms[j][i] = SecondOrderTerms[i][j];
    }

    double trSecondOrderTerms = alpha * trRiccihat - trDDalpha;

    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        SecondOrderTerms[i][j] -= 1./3 * trSecondOrderTerms * g_cov[i][j];
        SecondOrderTerms[j][i] = SecondOrderTerms[i][j];
    }

    const double BB[3][3] = { {Qaux[3], Qaux[4], Qaux[5]},
                              {Qaux[6], Qaux[7], Qaux[8]},
                              {Qaux[9], Qaux[10], Qaux[11]} };

    double TrBB = BB[0][0] + BB[1][1] + BB[2][2];
    const double beta[3] = {Q[17], Q[18], Q[19]};

    double dtgamma[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        dtgamma[i][j] = -2.0 * alpha * Aex[i][j]
                      - CCZ4itau * (det - 1.0) * g_cov[i][j]
                      - 2.0 / 3.0 * g_cov[i][j] * TrBB;
        double temp = 0;
        for (int k = 0; k < 3; k++)
        {
            dtgamma[i][j] += g_cov[k][i] * BB[j][k] + g_cov[k][j] * BB[i][k];
            temp += beta[k] * DD[k][i][j];
        }
        dtgamma[i][j] += CCZ4FO * 2.0 * temp;
    }

    const double Kex = Q[23];

    double dtAex[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        dtAex[i][j] = phi2 * SecondOrderTerms[i][j]
                    + alpha * Aex[i][j] * (Kex - 2. * Theta * CCZ4c)
                    - 2./3. * Aex[i][j] * TrBB;
        for (int k = 0; k < 3; k++)
        {
            dtAex[i][j] +=  -2. * alpha * Aex[i][k] * Amix[k][j]
                         + Aex[k][i] * BB[j][k]
                         + Aex[k][j] * BB[i][k];
        }
    }


    // k1 is already lapse-rescaled: retain k1, not alpha*k1, in damping.
    double dtKex = -TrDDalpha
                 + alpha * (TrRiccihat + Kex * Kex - 2.0 * CCZ4c * Theta * Kex)
                 - 3.0 * CCZ4k1 * (1.0 + CCZ4k2) * Theta;

    double dtchi = CCZ4FO * ((CCZ4Sp == 0) ? 1.0 : phi) * (beta[0]*PP[0]+beta[1]*PP[1]+beta[2]*PP[2])
                 + np / 3. * (alpha * Kex - TrBB) * chi;

    double dtalpha = - alpha * alpha * ga * (Kex - 2. * CCZ4c * Theta)
                   + CCZ4FO * Va * (beta[0]*AA[0]+beta[1]*AA[1]+beta[2]*AA[2]);

    const double AupAdown = Aex[0][0] * Aup[0][0]
                          + Aex[1][1] * Aup[1][1]
                          + Aex[2][2] * Aup[2][2]
                          + 2.0 * ( Aex[0][1] * Aup[0][1]
                                  + Aex[0][2] * Aup[0][2]
                                  + Aex[1][2] * Aup[1][2] );

    double dtTheta = 0.5 * alpha * CCZ4e * CCZ4e * ( TrRiccihat - AupAdown + 2./3. * Kex * Kex )
                   - alpha * CCZ4c * Theta * Kex
                   - CCZ4k1 * (2. + CCZ4k2) * Theta
                   - Va * (Zup[0]*AA[0]+Zup[1]*AA[1]+Zup[2]*AA[2]);

    // II_k = 2 alpha D_k^{ij} A_ij; only upper-triangular DDup is read.
    double II[3];
    for (int i = 0; i < 3; i++)
    {
        II[i] = 2.0 * alpha * ( DDup[i][0][0] * Aex[0][0]
                              + DDup[i][1][1] * Aex[1][1]
                              + DDup[i][2][2] * Aex[2][2]
                              + 2.0 * ( DDup[i][0][1] * Aex[0][1]
                                      + DDup[i][0][2] * Aex[0][2]
                                     + DDup[i][1][2] * Aex[1][2] ) );
    }

    double dtGhat[3];
    for (int i = 0; i < 3; i++)
    {
        double temp1=0, temp2=0, temp3=0, temp4=0, temp5=0, temp7=0;
        for (int j = 0; j < 3; j++)
        {
            temp1 += Gtilde[j] * BB[j][i];
            temp2 += g_contr[i][j] * AA[j];
            temp3 += DeltaGamma[j] * BB[j][i];
            temp4 += Aup[i][j] * AA[j];
            temp5 += Aup[i][j] * PP[j];
            temp7 += g_contr[i][j] * II[j];
        }
        const double temp6 = Christoffel_tilde[0][0][i] * Aup[0][0]
                           + Christoffel_tilde[1][1][i] * Aup[1][1]
                           + Christoffel_tilde[2][2][i] * Aup[2][2]
                           + 2.0 * ( Christoffel_tilde[0][1][i] * Aup[0][1]
                                   + Christoffel_tilde[0][2][i] * Aup[0][2]
                                   + Christoffel_tilde[1][2][i] * Aup[1][2] );

        dtGhat[i] = 2./3. * TrBB * ( Gtilde[i] + CCZ4k3 * DeltaGamma[i] )
                  - ( 2./3. * alpha * Kex + CCZ4k1 ) * DeltaGamma[i]
                  - temp1
                  - 2. * Va * Theta * temp2
                  - CCZ4k3 * temp3
                  - 2. * Va * temp4
                  - 6. * alpha * Vp * temp5
                  + 2. * alpha * temp6
                  - 2. * CCZ4FO * CCZ4s * temp7;
    }

    const double myb[3] = {Q[20], Q[21], Q[22]};

    double dtmyb[3];
    for (int i = 0; i < 3; i++) dtmyb[i] = CCZ4s * ( dtGhat[i] - CCZ4eta * myb[i] );

    // CCZ4s controls the shift driver; CCZ4b its advection terms (Kernels.h).
    // SO primary-variable advection is handled outside this source term.
    double dtbeta[3];

    for (int i = 0; i < 3; i++)
    {
        dtbeta[i] = CCZ4f * myb[i]
                   + CCZ4b * CCZ4FO * (beta[0]*BB[0][i]+beta[1]*BB[1][i]+beta[2]*BB[2][i]);

        dtbeta[i] *= CCZ4s;
    }

    S[0]  = dtgamma[0][0];
    S[1]  = dtgamma[0][1];
    S[2]  = dtgamma[0][2];
    S[3]  = dtgamma[1][1];
    S[4]  = dtgamma[1][2];
    S[5]  = dtgamma[2][2];
    S[6]  = dtAex[0][0];
    S[7]  = dtAex[0][1];
    S[8]  = dtAex[0][2];
    S[9]  = dtAex[1][1];
    S[10] = dtAex[1][2];
    S[11] = dtAex[2][2];

    S[12] = dtTheta;
    for (int i = 0; i < 3; i++) S[13+i] = dtGhat[i];
    S[16] = dtalpha;
    for (int i = 0; i < 3; i++) S[17+i] = dtbeta[i];
    for (int i = 0; i < 3; i++) S[20+i] = dtmyb[i];
    S[23] = dtKex;
    S[24] = dtchi;

    // The secondary entries. In the second-order formulation, they are not
    // evolved, and the caller may omit the pointer.
    if (!SecondOrder) {
        double dtAA[3];
        double iVa = (CCZ4Sa == 0) ? alpha : 1.0;

        for (int i = 0; i < 3; i++)
        {

          dtAA[i] = - alpha * AA[i] * ( (2. - CCZ4Sa) * ga + alpha * gaa ) * ( Kex - 2. * CCZ4c * Theta )
                 + CCZ4s * iVa * ga * II[i]
                 + BB[i][0]*AA[0]+BB[i][1]*AA[1]+BB[i][2]*AA[2];
        }

        double dtBB[3][3];

        for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3; i++)
        {
            double temp = 0.0;
            for (int k = 0; k < 3; k++)
                temp += BB[j][k] * BB[k][i];
            // Derivative of the advection term beta^k B_k^i of the shift equation
            dtBB[j][i] = CCZ4s * CCZ4b * temp;
        }

        double dtDD[3][3][3];

        for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++)
        {
            double temp = 0;
            for (int l = 0; l < 3; l++)
            {
                temp += DD[l][i][j] * BB[k][l]
                      + DD[k][l][i] * BB[j][l]
                      + DD[k][l][j] * BB[i][l];
            }
            dtDD[k][i][j] = - Va * AA[k] * Aex[i][j]
                          - 2./3. * TrBB * DD[k][i][j]
                          - 1./3. * g_cov[i][j] * II[k]
                          + temp;

        }

        double dtPP[3];
        for (int i = 0; i < 3; i++)
        {
            double temp = 0;
            for (int j = 0; j < 3; j++) temp += BB[i][j] * PP[j];
            dtPP[i] = 1./3. / Vp * ( Va * Kex * AA[i] - CCZ4s * II[i] )
                    + (1 - CCZ4Sp) * np/3. * (alpha * Kex - TrBB) * PP[i]
                    + temp;
        }

        for (int i = 0; i < 3; i++) Saux[i] = dtAA[i];
        Saux[3] = dtBB[0][0];
        Saux[4] = dtBB[0][1];
        Saux[5] = dtBB[0][2];
        Saux[6] = dtBB[1][0];
        Saux[7] = dtBB[1][1];
        Saux[8] = dtBB[1][2];
        Saux[9] = dtBB[2][0];
        Saux[10] = dtBB[2][1];
        Saux[11] = dtBB[2][2];
        Saux[12] = dtDD[0][0][0];
        Saux[13] = dtDD[0][0][1];
        Saux[14] = dtDD[0][0][2];
        Saux[15] = dtDD[0][1][1];
        Saux[16] = dtDD[0][1][2];
        Saux[17] = dtDD[0][2][2];
        Saux[18] = dtDD[1][0][0];
        Saux[19] = dtDD[1][0][1];
        Saux[20] = dtDD[1][0][2];
        Saux[21] = dtDD[1][1][1];
        Saux[22] = dtDD[1][1][2];
        Saux[23] = dtDD[1][2][2];
        Saux[24] = dtDD[2][0][0];
        Saux[25] = dtDD[2][0][1];
        Saux[26] = dtDD[2][0][2];
        Saux[27] = dtDD[2][1][1];
        Saux[28] = dtDD[2][1][2];
        Saux[29] = dtDD[2][2][2];
        for (int i = 0; i < 3; i++) Saux[30+i] = dtPP[i];
    }
  }


double CCZ4mu = 0.0;

void nonconservativeProductStateless(const double* const Q, const double* const gradQ, const double* x, double* h, double t, double dt, int normal, double* BgradQ
      
      )
{
    double* BgradQaux = BgradQ + 25;
    const double* Qaux = Q + 25;
    const double* gradQaux = gradQ + 25;

    // 1 in the first-order formulation: enables the advection terms which are
    // written in the secondary entries, and the trace constraint terms of Ghat.
    int CCZ4FO = SecondOrder ? 0 : 1;

    // The kernel holds no advection beta^k d_k Q_q which needs the derivative
    // of the entry q itself. The numerical scheme (lopsided stencils) or the
    // solver (central differences) adds these terms, and they must not be
    // counted twice
    // (src/exagrype/ccz4/adrs/0003-the-solver-picks-who-adds-the-advection.md).

    const double alpha = std::fmax(1e-4,Q[16]);

    const double alpha2 = alpha * alpha;
    // Same slicing-driver mapping as source() and CCZ4PlusScalarKernels.
    double ga  = 0.0;
    if (CCZ4LapseType == 0)
    {
      ga = 1.0;
    }
    else if (CCZ4LapseType == 1)
    {
      ga  =  2./alpha;
    }

    const double np = 1.0;
    const int CCZ4Sa = 0;
    const int CCZ4Sp = 0;

    double gradQin[58][3];
    for (int i = 0; i < 58; i++) 
    for (int j = 0; j < 3; j++) gradQin[i][j] = 0.0;

    // Only the derivative along the normal is given.
    for (int i = 0; i < 25; i++) gradQin[i][normal]    = gradQ[i];
    for (int i = 0; i < 33; i++) gradQin[25+i][normal] = gradQaux[i];

    const double g_cov[3][3] = { {Q[0], Q[1], Q[2]},
                                 {Q[1], Q[3], Q[4]},
                                 {Q[2], Q[4], Q[5]} };
    const double invdet = 1./(Q[0]*Q[3]*Q[5] - Q[0]*Q[4]*Q[4] - Q[1]*Q[1]*Q[5] + 2*Q[1]*Q[2]*Q[4] - Q[2]*Q[2]*Q[3]);

    const double g_contr_12 = -( Q[1]*Q[5]-Q[2]*Q[4])*invdet;
    const double g_contr_13 = -(-Q[1]*Q[4]+Q[2]*Q[3])*invdet;
    const double g_contr_23 = -( Q[0]*Q[4]-Q[2]*Q[1])*invdet;
    const double g_contr[3][3] = {{(Q[3]*Q[5]-Q[4]*Q[4])*invdet, g_contr_12, g_contr_13},
                                  {g_contr_12, (Q[0]*Q[5]-Q[2]*Q[2])*invdet, g_contr_23},
                                  {g_contr_13, g_contr_23, (Q[0]*Q[3]-Q[1]*Q[1])*invdet}};

    const double phi = std::fmax(1e-2,pow(Q[24],1.0/np));
    const double chi  = pow(phi,np);
    const double phi2 = phi*phi;

    double dPP[3][3] = { {gradQin[55][0],gradQin[56][0],gradQin[57][0]},
                         {gradQin[55][1],gradQin[56][1],gradQin[57][1]},
                         {gradQin[55][2],gradQin[56][2],gradQin[57][2]} };

    double dAA[3][3] = { {gradQin[25][0],gradQin[26][0],gradQin[27][0]},
                         {gradQin[25][1],gradQin[26][1],gradQin[27][1]},
                         {gradQin[25][2],gradQin[26][2],gradQin[27][2]} };

    const double dDD[3][3][3][3] = {
        {
            {
                {gradQin[37][0],gradQin[38][0],gradQin[39][0]}, {gradQin[38][0],gradQin[40][0],gradQin[41][0]}, {gradQin[39][0],gradQin[41][0],gradQin[42][0]},
            },
            {
                {gradQin[43][0],gradQin[44][0],gradQin[45][0]}, {gradQin[44][0],gradQin[46][0],gradQin[47][0]}, {gradQin[45][0],gradQin[47][0],gradQin[48][0]},
            },
            {
                {gradQin[49][0],gradQin[50][0],gradQin[51][0]}, {gradQin[50][0],gradQin[52][0],gradQin[53][0]}, {gradQin[51][0],gradQin[53][0],gradQin[54][0]}
            }
        },
        {
            {
                {gradQin[37][1],gradQin[38][1],gradQin[39][1]}, {gradQin[38][1],gradQin[40][1],gradQin[41][1]}, {gradQin[39][1],gradQin[41][1],gradQin[42][1]},
            },
            {
                {gradQin[43][1],gradQin[44][1],gradQin[45][1]}, {gradQin[44][1],gradQin[46][1],gradQin[47][1]}, {gradQin[45][1],gradQin[47][1],gradQin[48][1]},
            },
            {
                {gradQin[49][1],gradQin[50][1],gradQin[51][1]}, {gradQin[50][1],gradQin[52][1],gradQin[53][1]}, {gradQin[51][1],gradQin[53][1],gradQin[54][1]}
            }
        },
        {
            {
                {gradQin[37][2],gradQin[38][2],gradQin[39][2]}, {gradQin[38][2],gradQin[40][2],gradQin[41][2]}, {gradQin[39][2],gradQin[41][2],gradQin[42][2]},
            },
            {
                {gradQin[43][2],gradQin[44][2],gradQin[45][2]}, {gradQin[44][2],gradQin[46][2],gradQin[47][2]}, {gradQin[45][2],gradQin[47][2],gradQin[48][2]},
            },
            {
                {gradQin[49][2],gradQin[50][2],gradQin[51][2]}, {gradQin[50][2],gradQin[52][2],gradQin[53][2]}, {gradQin[51][2],gradQin[53][2],gradQin[54][2]}
            }
        }
    };

    const double dGhat[3][3] = {
        {gradQin[13][0],gradQin[14][0],gradQin[15][0]},
        {gradQin[13][1],gradQin[14][1],gradQin[15][1]},
        {gradQin[13][2],gradQin[14][2],gradQin[15][2]}
    };

    double Vp = (CCZ4Sp == 0) ? 1.0/np/chi : 1.0;

    const double trdPP = g_contr[0][0] * dPP[0][0]
                       + g_contr[1][1] * dPP[1][1]
                       + g_contr[2][2] * dPP[2][2]
                       + g_contr[0][1] * (dPP[0][1] + dPP[1][0])
                       + g_contr[0][2] * (dPP[0][2] + dPP[2][0])
                       + g_contr[1][2] * (dPP[1][2] + dPP[2][1]);

    double Riccihat[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        double temp1 = g_cov[0][i] * dGhat[j][0] + g_cov[0][j] * dGhat[i][0]
                     + g_cov[1][i] * dGhat[j][1] + g_cov[1][j] * dGhat[i][1]
                     + g_cov[2][i] * dGhat[j][2] + g_cov[2][j] * dGhat[i][2];
        double temp2 = g_contr[0][0] * dDD[0][0][i][j]
                     + g_contr[1][1] * dDD[1][1][i][j]
                     + g_contr[2][2] * dDD[2][2][i][j]
                     + g_contr[0][1] * (dDD[0][1][i][j] + dDD[1][0][i][j])
                     + g_contr[0][2] * (dDD[0][2][i][j] + dDD[2][0][i][j])
                     + g_contr[1][2] * (dDD[1][2][i][j] + dDD[2][1][i][j]);
        Riccihat[i][j] = 0.5 * Vp * (dPP[i][j] + dPP[j][i])
                       + 0.5 * temp1 - temp2 + Vp * g_cov[i][j] * trdPP;
        Riccihat[j][i] = Riccihat[i][j];
    }

    double trRiccihat = g_contr[0][0] * Riccihat[0][0]
                      + g_contr[1][1] * Riccihat[1][1]
                      + g_contr[2][2] * Riccihat[2][2]
                      + 2.0 * ( g_contr[0][1] * Riccihat[0][1]
                              + g_contr[0][2] * Riccihat[0][2]
                              + g_contr[1][2] * Riccihat[1][2] );
    double TrRiccihat = phi2 * trRiccihat;

    double Va = (CCZ4Sa == 0) ? 1.0 : alpha;

    double DDalpha[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        DDalpha[i][j] = 0.5 * Va * ( dAA[i][j] + dAA[j][i] );
        DDalpha[j][i] = DDalpha[i][j];
    }

    double trDDalpha = g_contr[0][0] * DDalpha[0][0]
                     + g_contr[1][1] * DDalpha[1][1]
                     + g_contr[2][2] * DDalpha[2][2]
                     + 2.0 * ( g_contr[0][1] * DDalpha[0][1]
                             + g_contr[0][2] * DDalpha[0][2]
                             + g_contr[1][2] * DDalpha[1][2] );
    double TrDDalpha = phi2 * trDDalpha;

    double SecondOrderTerms[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        SecondOrderTerms[i][j] = - DDalpha[i][j] + alpha * Riccihat[i][j];
        SecondOrderTerms[j][i] = SecondOrderTerms[i][j];
    }

    double trSecondOrderTerms = alpha * trRiccihat - trDDalpha;

    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        SecondOrderTerms[i][j] -= 1./3 * trSecondOrderTerms * g_cov[i][j];
        SecondOrderTerms[j][i] = SecondOrderTerms[i][j];
    }

    const double beta[3] = {Q[17], Q[18], Q[19]};

    const double dAex[3][3][3] = {
        {{gradQin[6][0],gradQin[7][0],gradQin[8][0]}, {gradQin[7][0], gradQin[9][0], gradQin[10][0]},  {gradQin[8][0], gradQin[10][0], gradQin[11][0]}},
        {{gradQin[6][1],gradQin[7][1],gradQin[8][1]}, {gradQin[7][1], gradQin[9][1], gradQin[10][1]},  {gradQin[8][1], gradQin[10][1], gradQin[11][1]}},
        {{gradQin[6][2],gradQin[7][2],gradQin[8][2]}, {gradQin[7][2], gradQin[9][2], gradQin[10][2]},  {gradQin[8][2], gradQin[10][2], gradQin[11][2]}}
    };

    double dtAex[3][3];
    for (int i = 0; i < 3; i++)
    for (int j = i; j < 3; j++)
    {
        dtAex[i][j] = phi2 * SecondOrderTerms[i][j];
    }

    const double dKex[3] = {gradQin[23][0], gradQin[23][1], gradQin[23][2]};

    double dtKex = - TrDDalpha + alpha * TrRiccihat;

    const double dTheta[3] = {gradQin[12][0],gradQin[12][1],gradQin[12][2]};
    double dtTheta = 0.5 * alpha * CCZ4e * CCZ4e * TrRiccihat;

    const double dBB[3][3][3] = {
        {
            {gradQin[28][0],gradQin[29][0],gradQin[30][0]}, {gradQin[31][0],gradQin[32][0],gradQin[33][0]}, {gradQin[34][0],gradQin[35][0],gradQin[36][0]}
        },
        {
            {gradQin[28][1],gradQin[29][1],gradQin[30][1]}, {gradQin[31][1],gradQin[32][1],gradQin[33][1]}, {gradQin[34][1],gradQin[35][1],gradQin[36][1]}
        },
        {
            {gradQin[28][2],gradQin[29][2],gradQin[30][2]}, {gradQin[31][2],gradQin[32][2],gradQin[33][2]}, {gradQin[34][2],gradQin[35][2],gradQin[36][2]}
        }
    };

    double JJ[3];
    for (int i = 0; i < 3; i++)
    {
        JJ[i] = alpha * ( g_contr[0][0] * dAex[i][0][0]
                        + g_contr[1][1] * dAex[i][1][1]
                        + g_contr[2][2] * dAex[i][2][2]
                        + 2.0 * ( g_contr[0][1] * dAex[i][0][1]
                                + g_contr[0][2] * dAex[i][0][2]
                                + g_contr[1][2] * dAex[i][1][2] ) );
    }

    double dtGhat[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 3; i++)
    {
        double temp1=0, temp2=0, temp3=0;
        for (int j = 0; j < 3; j++)
        {
            temp1 += g_contr[i][j] * ( alpha * (dTheta[j] - 2./3. * dKex[j]) + CCZ4FO * CCZ4s * JJ[j] );
            for (int k = 0; k < 3; k++)
            {
                temp2 += g_contr[j][k] * dBB[j][k][i];
                temp3 += g_contr[i][j] * ( dBB[j][k][k] + dBB[k][j][k] );
            }
        }
        dtGhat[i] = 2. * temp1 + CCZ4s * temp2 + CCZ4s * 1./6. * temp3;
    }

    double dtmyb[3];
    for (int i = 0; i < 3; i++)
    {
        // d_t b = s ( d_t Ghat - eta b + CCZ4b (beta^k d_k b - beta^k d_k Ghat) ),
        // where d_t Ghat comprises the advection of Ghat. dtGhat lacks this
        // advection, which is added outside of the kernel together with the
        // one of b. For the shifting shift (CCZ4b=1), the advection of Ghat
        // hence cancels, and only the one of b is left, which is added
        // outside, too. The non-shifting shift (CCZ4b=0) keeps the advection
        // of Ghat, which the kernel adds
        // (src/exagrype/ccz4/adrs/0002-ccz4b-selects-the-shifting-or-the-non-shifting-shift.md).
        dtmyb[i] = dtGhat[i];
        if (CCZ4b == 0)
        {
            dtmyb[i] += beta[0]*dGhat[0][i]+beta[1]*dGhat[1][i]+beta[2]*dGhat[2][i];
        }
        dtmyb[i] *= CCZ4s;
    }

    // Return B(Q) grad(Q), the negative of the derivative RHS computed above.
    BgradQ[0]  = 0.0;
    BgradQ[1]  = 0.0;
    BgradQ[2]  = 0.0;
    BgradQ[3]  = 0.0;
    BgradQ[4]  = 0.0;
    BgradQ[5]  = 0.0;
    BgradQ[6]  = -dtAex[0][0];
    BgradQ[7]  = -dtAex[0][1];
    BgradQ[8]  = -dtAex[0][2];
    BgradQ[9]  = -dtAex[1][1];
    BgradQ[10] = -dtAex[1][2];
    BgradQ[11] = -dtAex[2][2];

    BgradQ[12] = -dtTheta;
    for (int i = 0; i < 3; i++) BgradQ[13+i] = -dtGhat[i];
    BgradQ[16] = 0.0;
    for (int i = 0; i < 3; i++) BgradQ[17+i] = 0.0;
    for (int i = 0; i < 3; i++) BgradQ[20+i] = -dtmyb[i];



    BgradQ[23] = -dtKex;
    BgradQ[24] = 0.0;

    // The secondary entries. In the second-order formulation, they are not
    // evolved, and the caller may omit the pointer.
    if (!SecondOrder) {
        double dtAA[3] = {0.0, 0.0, 0.0};
        double iVa = (CCZ4Sa == 0) ? alpha : 1.0;

        for (int i = 0; i < 3; i++)
        {
            dtAA[i] = -alpha * iVa * ga * ( dKex[i] - 2. * CCZ4c * dTheta[i] )
                    - CCZ4s * iVa * ga * JJ[i];
        }

        double dtBB[3][3] = {{CCZ4f*gradQin[20][0],CCZ4f*gradQin[21][0],CCZ4f*gradQin[22][0]},
                             {CCZ4f*gradQin[20][1],CCZ4f*gradQin[21][1],CCZ4f*gradQin[22][1]},
                             {CCZ4f*gradQin[20][2],CCZ4f*gradQin[21][2],CCZ4f*gradQin[22][2]}};
        for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3; i++)
        {
            double temp1=0, temp2=0;
            for (int k = 0; k < 3; k++)
            {
                temp1 += g_contr[i][k] * (dPP[j][k] - dPP[k][j]);
                for (int l = 0; l < 3; l++)
                for (int m = 0; m < 3; m++) temp2 += g_contr[i][k] * g_contr[l][m] * (dDD[j][m][k][l] - dDD[m][j][k][l]);
            }
            dtBB[j][i] += CCZ4mu * alpha2 * (Vp * temp1 - temp2);
            dtBB[j][i] *= CCZ4s;
        }

        double dtDD[3][3][3];
        for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++)
        {
            double temp1=0, temp2=0;
            for (int l = 0; l < 3; l++)
            {
                temp1 += g_cov[i][j]* (dBB[k][l][l] + dBB[l][k][l]);
                temp2 += g_cov[l][i]* (dBB[k][j][l] + dBB[j][k][l]) + g_cov[l][j] * (dBB[k][i][l]+dBB[i][k][l]);
            }
            dtDD[k][i][j] = -alpha * dAex[k][i][j] + 1./3. * g_cov[i][j] * JJ[k]
                          - CCZ4s * 1./6. * temp1 + CCZ4s * 1./4. * temp2;
        }

        double dtPP[3];
        for (int i = 0; i < 3; i++)
        {
            double temp=0;
            for (int j = 0; j < 3; j++) temp += dBB[i][j][j] + dBB[j][i][j];
            dtPP[i] = 1./3./Vp * (alpha * dKex[i] + CCZ4s * JJ[i])
                    - CCZ4s * 1./6./Vp * temp;
        }

        for (int i = 0; i < 3; i++) BgradQaux[i] = -dtAA[i];
        BgradQaux[3] = -dtBB[0][0];
        BgradQaux[4] = -dtBB[0][1];
        BgradQaux[5] = -dtBB[0][2];
        BgradQaux[6] = -dtBB[1][0];
        BgradQaux[7] = -dtBB[1][1];
        BgradQaux[8] = -dtBB[1][2];
        BgradQaux[9] = -dtBB[2][0];
        BgradQaux[10] = -dtBB[2][1];
        BgradQaux[11] = -dtBB[2][2];
        BgradQaux[12] = -dtDD[0][0][0];
        BgradQaux[13] = -dtDD[0][0][1];
        BgradQaux[14] = -dtDD[0][0][2];
        BgradQaux[15] = -dtDD[0][1][1];
        BgradQaux[16] = -dtDD[0][1][2];
        BgradQaux[17] = -dtDD[0][2][2];
        BgradQaux[18] = -dtDD[1][0][0];
        BgradQaux[19] = -dtDD[1][0][1];
        BgradQaux[20] = -dtDD[1][0][2];
        BgradQaux[21] = -dtDD[1][1][1];
        BgradQaux[22] = -dtDD[1][1][2];
        BgradQaux[23] = -dtDD[1][2][2];
        BgradQaux[24] = -dtDD[2][0][0];
        BgradQaux[25] = -dtDD[2][0][1];
        BgradQaux[26] = -dtDD[2][0][2];
        BgradQaux[27] = -dtDD[2][1][1];
        BgradQaux[28] = -dtDD[2][1][2];
        BgradQaux[29] = -dtDD[2][2][2];
        for (int i = 0; i < 3; i++) BgradQaux[30+i] = -dtPP[i];
    }
}
}