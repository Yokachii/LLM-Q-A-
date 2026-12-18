/* Tests du MODELE COMPLET (MLP + attention), avec tes vraies fonctions :
 *   TEST 1 : gradient check de update_modele (paramètres de l'attention, embeddings, poids de la couche 0...)
 *   TEST 2 : sauvegarde -> chargement : les prédictions doivent être identiques
 *   TEST 3 : tâche de rappel (clé cachée dans du bruit) : avec attention contre sans attention
 *
 * Compile (depuis la racine du projet, adapte les chemins) :
 *   cc -O2 -Wall -Wextra -o t_modele test/t_modele.c src/perceptron.c src/attention.c src/dataset.c src/token.c src/file.c -lm
 * Code de retour : 0 si tout passe. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "../include/perceptron.h"
#include "../include/dataset.h"
#include "../include/file.h"

static int echecs = 0;

/* Construit un modèle avec un vocabulaire de V caractères distincts (ids 0..V-1), sans fusion BPE.
 * Deux appels avec la même graine donnent deux modèles identiques. */
static Modele *build(int V, int d, int N, int NL, int da, int H, int nc, double lr, unsigned seed){
    srand(seed);
    const char *alphabet = "abcdefghijklmnopqrstuvwxyz";
    Tokenizer *tk = bpe_train((const unsigned char *)alphabet, V, V);
    Vocab *voc = new_vocab(tk, d);
    Reseau *net = new_network(nc, H, lr, NL * d + da, voc->V);
    return new_modele(N, NL, da, 1, voc, net);
}
static void detruire(Modele *m){ Reseau *n = m->net; Vocab *v = m->voc; free_modele(m); free_network(n); free_vocab(v); }

static double perte_ex(Modele *m, int *ctx, int cible){
    double *p = forward_modele(m, ctx);
    return -log(fmax(p[cible], 1e-12));
}

/* ---------------- TEST 1 ---------------- */
static void gradcheck(int da){
    int V = 12, d = 6, N = 8, NL = 2, H = 10;
    Modele *A = build(V, d, N, NL, da, H, 1, 1.0, 7);     /* taux = 1 : variation = -gradient */
    Modele *B = build(V, d, N, NL, da, H, 1, 1.0, 7);
    int ctx[8] = {5, 1, 6, 7, 8, 9, 3, 4};                 /* token 1 : une seule fois, hors fenêtre plate */
    int cible = 3;
    int L = A->net->nb_layer;

    struct { const char *nom; double *pa, *pb; int ok_si_da; } t[12];
    int n = 0;
    #define AJ(NOM, EXPR_A, EXPR_B, SI_DA) do { t[n].nom = NOM; t[n].pa = &(EXPR_A); t[n].pb = &(EXPR_B); t[n].ok_si_da = SI_DA; n++; } while (0)
    AJ("emb dernier token (fenetre plate)", A->voc->emb[ctx[N-1]][2], B->voc->emb[ctx[N-1]][2], 0);
    AJ("poids couche 0 sur la fenetre",     A->net->Layers[0]->poids[4][1], B->net->Layers[0]->poids[4][1], 0);
    AJ("poids couche sortie",               A->net->Layers[L-1]->poids[2][3], B->net->Layers[L-1]->poids[2][3], 0);
    if (da > 0) {
        AJ("Wk",                      A->att->Wk[1][2], B->att->Wk[1][2], 1);
        AJ("Wq",                      A->att->Wq[3][1], B->att->Wq[3][1], 1);
        AJ("Wv",                      A->att->Wv[0][4], B->att->Wv[0][4], 1);
        AJ("P[3]",                    A->att->P[3][2], B->att->P[3][2], 1);
        AJ("emb token pos 1 (attention seule)", A->voc->emb[ctx[1]][3], B->voc->emb[ctx[1]][3], 1);
        AJ("poids couche 0 sur c",    A->net->Layers[0]->poids[4][NL*d + 2], B->net->Layers[0]->poids[4][NL*d + 2], 1);
    }
    double num[12], avant[12], eps = 1e-6;
    for (int i = 0; i < n; i++) {
        double o = *t[i].pa;
        *t[i].pa = o + eps; double lp = perte_ex(A, ctx, cible);
        *t[i].pa = o - eps; double lm = perte_ex(A, ctx, cible);
        *t[i].pa = o;
        num[i] = (lp - lm) / (2 * eps);
        avant[i] = *t[i].pb;
    }
    update_modele(B, ctx, cible);
    printf("TEST 1 : gradient du modele complet (da=%d) : numerique vs update_modele\n", da);
    for (int i = 0; i < n; i++) {
        double ana = avant[i] - *t[i].pb;
        double err = fabs(num[i] - ana);
        int ok = err < 1e-8 + 1e-6 * fabs(ana);
        if (!ok) echecs++;
        printf("  %-38s num=% .6f  ana=% .6f  ecart=%.1e  %s\n", t[i].nom, num[i], ana, err, ok ? "OK" : "<-- ECHEC");
    }
    detruire(A); detruire(B);
}

/* ---------------- TEST 2 ---------------- */
static void aller_retour(int N, int NL, int da){
    int V = 12, d = 6, H = 10;
    Modele *M = build(V, d, N, NL, da, H, 1, 0.05, 3);
    int ctx[8] = {5, 1, 6, 7, 8, 9, 3, 4};
    for (int it = 0; it < 50; it++) update_modele(M, ctx, it % V);          /* on bouge un peu les poids */
    creer_dossier("/tmp/t_modele_rt");
    char chemin[64]; snprintf(chemin, sizeof chemin, "/tmp/t_modele_rt/last.txt");
    int r = sauver_modele(M, chemin);
    Modele *R = (r == 0) ? charger_modele(chemin) : NULL;
    int ok = (R != NULL) && R->NL == NL && ((da > 0) == (R->att != NULL));
    double diff = 1e9;
    if (ok) {
        double *p1 = forward_modele(M, ctx), *p2 = forward_modele(R, ctx);
        diff = 0; for (int k = 0; k < V; k++) diff += fabs(p1[k] - p2[k]);
        ok = diff < 1e-6;
    }
    if (!ok) echecs++;
    printf("TEST 2 : sauvegarde/chargement  N=%d NL=%d da=%d : %s   (ecart sur les probabilites = %.1e)\n",
           N, NL, da, ok ? "OK" : "<-- ECHEC", diff);
    if (R) detruire(R);
    detruire(M);
}

/* ---------------- TEST 3 ---------------- */
static int tirer(int *ctx, int N, int V, int *pos){
    for (int j = 0; j < N - 1; j++) ctx[j] = 9 + rand() % (V - 9);
    int cle = rand() % 8;
    *pos = rand() % (N - 2);
    ctx[*pos] = cle;
    ctx[N - 1] = 8;                                   /* marqueur */
    return cle;
}
static double rappel(int da, int NL){
    int V = 20, d = 16, N = 16, H = 32;
    Modele *m = build(V, d, N, NL, da, H, 0, 0.02, 5);
    srand(123);
    int ctx[16], pos;
    double somme = 0; long n = 0;
    printf("  --- %s (N=%d, NL=%d, da=%d) ---\n", da ? "AVEC attention" : "SANS attention", N, NL, da);
    for (long it = 1; it <= 150000; it++) {
        int cle = tirer(ctx, N, V, &pos);
        somme += update_modele(m, ctx, cle); n++;
        if (it % 50000 == 0) { printf("  it=%6ld  perte moyenne = %.3f\n", it, somme / n); somme = 0; n = 0; }
    }
    int ok = 0, tot = 2000;
    for (int s = 0; s < tot; s++) {
        int cle = tirer(ctx, N, V, &pos);
        ok += (argmax_proba(forward_modele(m, ctx), V) == cle);
    }
    double prec = 100.0 * ok / tot;
    if (da > 0) {
        int cle = tirer(ctx, N, V, &pos);
        forward_modele(m, ctx);
        printf("  attention sur un exemple (cle %d en position %d) :\n   p =", cle, pos);
        for (int j = 0; j < N; j++) printf(" %.2f", m->att->p[0][j]);
        printf("\n");
    }
    detruire(m);
    return prec;
}

int main(void){
    gradcheck(5);
    gradcheck(0);
    aller_retour(8, 2, 5);        /* attention + fenetre plate reduite */
    aller_retour(8, 8, 0);        /* ancien format : tout le contexte, sans attention */
    aller_retour(8, 3, 0);        /* fenetre plate reduite SANS attention (le cas qui perdait NL) */
    printf("TEST 3 : tache de rappel (hasard = 12.5 %%)\n");
    double sans = rappel(0, 2), avec = rappel(16, 2);
    printf("  precision SANS attention = %.1f %%   AVEC attention = %.1f %%\n", sans, avec);
    if (!(avec > 95.0 && sans < 30.0)) echecs++;
    printf(echecs ? "\n%d ECHEC(S)\n" : "\nTOUS LES TESTS PASSENT\n", echecs);
    return echecs ? 1 : 0;
}