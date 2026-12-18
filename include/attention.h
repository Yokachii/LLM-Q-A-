#ifndef ATTENTION_H
#define ATTENTION_H

/* Attention multi-têtes, une seule requête par fenêtre.
 *
 *  - N   : longueur de la fenêtre de contexte (nombre de tokens lus)
 *  - d   : taille d'un embedding
 *  - da  : taille totale de la sortie c (= nh * dh)
 *  - nh  : nombre de têtes (da doit être divisible par nh)
 *  - nq  : nombre de derniers tokens qui construisent la requête (>= 1)
 *
 * Entrée de chaque token : E_j = emb[token_j] + P_j  (P = position apprise)
 * Requête : q = Wq . [E_{N-nq} | ... | E_{N-1}]      (Wq : da x nq*d)
 * Clés / valeurs : k_j = Wk . E_j,  v_j = Wv . E_j    (da x d)
 * Tête h  : lignes [h*dh, (h+1)*dh) de q, k, v.
 */
typedef struct {
    int N, d, da, nh, dh, nq;

    /* paramètres */
    double **Wq, **Wk, **Wv;        /* Wq: da x (nq*d) ; Wk, Wv: da x d */
    double **P;                   /* N x d */

    /* gradients ACCUMULÉS (remis à zéro par attention_step) */
    double **dWq, **dWk, **dWv, **dP;

    /* caches de la passe avant */
    double **E;                   /* N x d  */
    double *q;                   /* da     */
    double **K, **V;               /* N x da */
    double **p;                   /* nh x N : poids d'attention de chaque tête */
    double *c;                   /* da     : sortie */

    /* tampons de la passe arrière */
    double *dq;                   /* da */
    double *dp;                   /* N : UN vecteur (pas **), réutilisé pour chaque tête */
    double **dK, **dV;            /* N x da */
    double **dE;                  /* N x d : gradient sur emb[token_j] (et sur P_j) */
} Attention;

Attention *new_attention(int N, int d, int da, int nh, int nq);
void free_attention(Attention *a);

/* Calcule a->c à partir des N tokens ctx[0..N-1]. emb[t] = vecteur de taille d. */
void attention_forward(Attention *a, double **emb, const int *ctx);

/* dc = dL/dc (taille da). Accumule dWq/dWk/dWv/dP et remplit a->dE.
 * Ne modifie AUCUN poids : c'est a->dE que l'appelant applique aux embeddings. */
void attention_backward(Attention *a, const double *dc);

/* W -= lr * dW pour Wq, Wk, Wv, P, puis remet les gradients à zéro. */
void attention_step(Attention *a, double lr);

/* Copie les poids (pour le rollback). Mêmes dimensions exigées. */
void attention_copie(Attention *dst, const Attention *src);

#endif
