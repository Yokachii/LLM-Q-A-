#include "../include/attention.h"

#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <errno.h>
#include <sys/stat.h>


static double **alloc_mat(int lignes, int colonnes){
    double **m = malloc((size_t)lignes * sizeof(double *));
    for (int r = 0; r < lignes; r++) m[r] = calloc((size_t)colonnes, sizeof(double));   /* calloc : tout à 0 */
    return m;
}
static void free_mat(double **m, int lignes){
    if (m == NULL) return;
    for (int r = 0; r < lignes; r++) free(m[r]);
    free(m);
}
static double alea(double s){ return ((double)rand() / RAND_MAX * 2.0 - 1.0) * s; }   /* uniforme dans [-s, s] */



Attention *new_attention(int N, int d, int da, int nh, int nq){
    if (N < 1 || d < 1 || da < 1 || nh < 1 || da % nh != 0 || nq < 1 || nq > N) return NULL;
    if (nh != 1 || nq != 1) { fprintf(stderr, "attention : nh et nq doivent valoir 1 pour l'instant\n"); return NULL; }

    Attention *a = calloc(1, sizeof(Attention));
    a->N = N; a->d = d; a->da = da; a->nh = nh; a->dh = da / nh; a->nq = nq;   /* ne pas oublier de les ranger ! */

    a->Wq = alloc_mat(da, nq * d);  a->Wk = alloc_mat(da, d);  a->Wv = alloc_mat(da, d);
    a->P  = alloc_mat(N, d);
    a->dWq = alloc_mat(da, nq * d); a->dWk = alloc_mat(da, d); a->dWv = alloc_mat(da, d);
    a->dP = alloc_mat(N, d);

    a->E = alloc_mat(N, d);
    a->q = calloc((size_t)da, sizeof(double));
    a->K = alloc_mat(N, da);  a->V = alloc_mat(N, da);
    a->p = alloc_mat(nh, N);
    a->c = calloc((size_t)da, sizeof(double));

    a->dq = calloc((size_t)da, sizeof(double));
    a->dp = calloc((size_t)N, sizeof(double));
    a->dK = alloc_mat(N, da); a->dV = alloc_mat(N, da);
    a->dE = alloc_mat(N, d);

    /* initialisation : sans elle les poids valent 0 et rien ne s'apprend */
    double s = sqrt(3.0 / d), sq = sqrt(3.0 / (nq * d));
    for (int r = 0; r < da; r++) {
        for (int i = 0; i < nq * d; i++) a->Wq[r][i] = alea(sq);
        for (int i = 0; i < d; i++) { a->Wk[r][i] = alea(s); a->Wv[r][i] = alea(s); }
    }
    for (int j = 0; j < N; j++) for (int i = 0; i < d; i++) a->P[j][i] = alea(0.1);
    return a;
}

void free_attention(Attention *a){
    if (a == NULL) return;
    int N = a->N, da = a->da;
    free_mat(a->Wq, da);
    free_mat(a->Wk, da);
    free_mat(a->Wv, da);
    free_mat(a->P, N);
    free_mat(a->dWq, da);
    free_mat(a->dWk, da);
    free_mat(a->dWv, da);
    free_mat(a->dP, N);
    free_mat(a->E, N);
    free(a->q);
    free_mat(a->K, N);
    free_mat(a->V, N);
    free_mat(a->p, a->nh);
    free(a->c);
    free(a->dq);
    free(a->dp);
    free_mat(a->dK, N);
    free_mat(a->dV, N);
    free_mat(a->dE, N);
    free(a);
}

// Mat[l][col]
void matvec(double **W, const double *x, double *y, int lignes, int colonnes){
    for(int i = 0;
        i<lignes; i++){
        double res = 0;
        for(int j = 0; j<colonnes; j++){
            res += W[i][j] * x[j];
        }
        y[i] = res;
    }
}

static void softmax(double *z, int n){
    double m = z[0];
    for (int i = 1; i < n; i++) if (z[i] > m) m = z[i];
    double s = 0.0;
    for (int i = 0; i < n; i++) { z[i] = exp(z[i] - m); s += z[i]; }
    for (int i = 0; i < n; i++) z[i] /= s;
}

/* Calcule a->c à partir des N tokens ctx[0..N-1]. emb[t] = vecteur de taille d. (une tête, nq = 1) */
void attention_forward(Attention *a, double **emb, const int *ctx){
    int N = a->N, d = a->d, da = a->da;
    double *p = a->p[0];                          /* la tête 0 : p[j] est plus lisible que a->p[0][j] */

    /* 1. E_j = embedding du token + embedding de position */
    for (int j = 0; j < N; j++)
        for (int i = 0; i < d; i++)
            a->E[j][i] = emb[ctx[j]][i] + a->P[j][i];

    /* 2. requête : uniquement à partir du DERNIER token */
    matvec(a->Wq, a->E[N - 1], a->q, da, d);

    /* 3. clés et valeurs : pour TOUS les tokens */
    for (int j = 0; j < N; j++) {
        matvec(a->Wk, a->E[j], a->K[j], da, d);
        matvec(a->Wv, a->E[j], a->V[j], da, d);
    }

    /* 4. scores s_j = (q . k_j) / sqrt(da), rangés dans p puis softmax */
    for (int j = 0; j < N; j++) {
        double s = 0.0;
        for (int r = 0; r < da; r++) s += a->q[r] * a->K[j][r];
        p[j] = s / sqrt((double)da);
    }
    softmax(p, N);

    /* 5. c = somme_j p_j * v_j */
    for (int r = 0; r < da; r++) a->c[r] = 0.0;
    for (int j = 0; j < N; j++)
        for (int r = 0; r < da; r++)
            a->c[r] += p[j] * a->V[j][r];
}

/* dc = dL/dc (taille da). Accumule dWq/dWk/dWv/dP et remplit a->dE.
 * Ne modifie AUCUN poids : c'est a->dE que l'appelant applique aux embeddings.
 * (une tête, nq = 1 : la requête ne vient que du dernier token) */
void attention_backward(Attention *a, const double *dc){
    int N = a->N, d = a->d, da = a->da;
    double *p = a->p[0];
    double scale = 1.0 / sqrt((double)da);

    /* 1. c = somme_j p_j v_j
     *    dV_j = p_j * dc          dp_j = dc . v_j          t = somme_j p_j dp_j */
    double t = 0.0;
    for (int j = 0; j < N; j++) {
        double s = 0.0;
        for (int r = 0; r < da; r++) {
            a->dV[j][r] = p[j] * dc[r];
            s += dc[r] * a->V[j][r];
        }
        a->dp[j] = s;
        t += p[j] * s;
    }

    /* 2. softmax puis score s_j = q.k_j / sqrt(da)
     *    ds_j = p_j (dp_j - t) / sqrt(da)
     *    dq += ds_j k_j           dK_j = ds_j q                                     */
    for (int r = 0; r < da; r++) a->dq[r] = 0.0;
    for (int j = 0; j < N; j++) {
        double ds = p[j] * (a->dp[j] - t) * scale;
        for (int r = 0; r < da; r++) {
            a->dq[r]    += ds * a->K[j][r];
            a->dK[j][r]  = ds * a->q[r];
        }
    }

    /* 3. projections k_j = Wk E_j et v_j = Wv E_j (tous les tokens)
     *    dWk += dK_j (x) E_j      dWv += dV_j (x) E_j
     *    dE_j = Wk^T dK_j + Wv^T dV_j        (les poids n'ont PAS encore bougé)    */
    for (int j = 0; j < N; j++) for (int i = 0; i < d; i++) a->dE[j][i] = 0.0;   /* on accumule avec += */
    for (int j = 0; j < N; j++) {
        for (int r = 0; r < da; r++) {
            double gk = a->dK[j][r], gv = a->dV[j][r];
            for (int i = 0; i < d; i++) {
                a->dE[j][i]  += a->Wk[r][i] * gk + a->Wv[r][i] * gv;
                a->dWk[r][i] += gk * a->E[j][i];
                a->dWv[r][i] += gv * a->E[j][i];
            }
        }
    }

    /* 4. requête q = Wq E_dernier : seulement le dernier token
     *    dWq += dq (x) E_dernier      dE_dernier += Wq^T dq                          */
    int last = N - 1;
    for (int r = 0; r < da; r++) {
        double g = a->dq[r];
        for (int i = 0; i < d; i++) {
            a->dE[last][i] += a->Wq[r][i] * g;
            a->dWq[r][i]   += g * a->E[last][i];
        }
    }

    /* 5. E_j = emb[token_j] + P_j  =>  dP_j += dE_j  (et dE_j est aussi le gradient de l'embedding) */
    for (int j = 0; j < N; j++)
        for (int i = 0; i < d; i++)
            a->dP[j][i] += a->dE[j][i];
}

/* W -= lr * dW pour Wq, Wk, Wv, P, puis remet les gradients à zéro. */
void attention_step(Attention *a, double lr){
    int N = a->N, d = a->d, da = a->da, nqd = a->nq * a->d;
    for (int r = 0; r < da; r++) {
        for (int i = 0; i < nqd; i++) { a->Wq[r][i] -= lr * a->dWq[r][i]; a->dWq[r][i] = 0.0; }
        for (int i = 0; i < d; i++) {
            a->Wk[r][i] -= lr * a->dWk[r][i]; a->dWk[r][i] = 0.0;
            a->Wv[r][i] -= lr * a->dWv[r][i]; a->dWv[r][i] = 0.0;
        }
    }
    for (int j = 0; j < N; j++)
        for (int i = 0; i < d; i++) { a->P[j][i] -= lr * a->dP[j][i]; a->dP[j][i] = 0.0; }
}

/* Copie les poids (pour le rollback). Mêmes dimensions exigées. */
void attention_copie(Attention *dst, const Attention *src){
    int nqd = src->nq * src->d;
    for (int r = 0; r < src->da; r++) {
        memcpy(dst->Wq[r], src->Wq[r], (size_t)nqd * sizeof(double));
        memcpy(dst->Wk[r], src->Wk[r], (size_t)src->d * sizeof(double));
        memcpy(dst->Wv[r], src->Wv[r], (size_t)src->d * sizeof(double));
    }
    for (int j = 0; j < src->N; j++)
        memcpy(dst->P[j], src->P[j], (size_t)src->d * sizeof(double));
}