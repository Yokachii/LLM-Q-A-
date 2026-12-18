#include "../include/perceptron.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <errno.h>
#include <sys/stat.h>

// Multiplicateur du taux d'apprentissage pour Wq/Wk/Wv/P. Les gradients de Wq et Wk sont ~10 à 50 fois
// plus petits que ceux de Wv : si l'attention reste "plate" (p ~ 1/N partout), essaie 3.0 ou 5.0.
static const double LR_ATT = 1.0;

void softmax(double *z, int n){
    double m = z[0];
    for (int i = 1; i < n; i++) if (z[i] > m) m = z[i];     // plus grand logit

    double somme = 0.0;
    for (int i = 0; i < n; i++) {
        z[i] = exp(z[i] - m);                               // stable : exposant <= 0
        somme += z[i];
    }
    for (int i = 0; i < n; i++) z[i] /= somme;               // la somme des sorties vaut 1
}

// n = longueur du contexte (fenêtre vue par l'attention)
// NL = fenêtre plate : les NL derniers tokens, mis bout à bout comme avant (1 <= NL <= n)
// da = taille du vecteur c de l'attention (0 = pas d'attention), nh = nb de têtes
Modele *new_modele(int n, int NL, int da, int nh, Vocab *voc, Reseau *net){

    int dimE = NL * voc->d + da;     // entrée de la couche 0 : [NL embeddings | c]
    if (NL < 1 || NL > n || da < 0 || net->Layers[0]->dim != dimE || net->Layers[net->nb_layer - 1]->nb_neuronnes != voc->V) {
        fprintf(stderr, "Erreur : dimensions du réseau incompatibles (entrée attendue = NL*d + da = %d) -> Changez le réseau\n", dimE);
        return NULL;
    }

    Attention *att = NULL;
    if (da > 0) {
        att = new_attention(n, voc->d, da, nh, 1);     // nq = 1 : la requête vient du dernier token
        if (att == NULL) {
            fprintf(stderr, "Erreur : paramètres d'attention invalides (da divisible par nh ? nh = 1 ?)\n");
            return NULL;
        }
    }

    Modele *m = malloc(sizeof(Modele));

    m->N=n;
    m->NL=NL;
    m->att=att;
    m->voc=voc;
    m->net=net;
    m->x=malloc(sizeof(double)*dimE);
    m->name=calloc(1024, 1);          // calloc (et non malloc) : writelog affiche name avec %s, il doit finir par \0
    m->dx=malloc(sizeof(double)*dimE);
    m->a=malloc(sizeof(double*)*net->nb_layer);
    m->delta=malloc(sizeof(double*)*net->nb_layer);

    m->nbEpoque=0;
    m->nbTraining=0;
    m->version=0;

    for(int i = 0; i<net->nb_layer;i++){
        Couche *l = net->Layers[i];
        m->a[i]=malloc(sizeof(double)*l->nb_neuronnes);
        m->delta[i]=malloc(sizeof(double)*l->nb_neuronnes);
    }

    return m;
}

void free_modele(Modele *m){
    if (m == NULL) return;
    for (int i = 0; i < m->net->nb_layer; i++) {
        free(m->a[i]);
        free(m->delta[i]);
    }
    free(m->a);
    free(m->delta);
    free(m->x);
    free(m->dx);
    free(m->name);
    free_attention(m->att);   // accepte NULL
    free(m);          // ne libère ni voc ni net
}

Reseau *new_network(int nb_couche_cache, int nb_neuronnes_ch, double taux, int dimE, int dimO){
    Reseau *res = malloc(sizeof(Reseau));

    res->nb_layer=2+nb_couche_cache;
    
    Couche **layers = malloc(sizeof(Couche*)*(res->nb_layer));

    int dimL0 = nb_neuronnes_ch;

    Couche *entree = new_layer(dimE,taux,dimL0,ACT_TANH);

    layers[0] = entree;

    for(int i = 0; i<nb_couche_cache;i++){
        int dimL = nb_neuronnes_ch;
        if(i==0) dimL=dimL0;
        Couche *l = new_layer(dimL,taux,nb_neuronnes_ch,ACT_TANH);
        layers[i+1] = l;
    }

    Couche *out = new_layer(nb_neuronnes_ch,taux,dimO,ACT_SOFTMAX);

    layers[res->nb_layer-1] = out;

    res->Layers=layers;

    return res;
}

void display_network(Reseau n){
    printf("Taux : %.2f\n",n.Layers[0]->taux);
    printf("\nCouche d'entré :\n");
    display_perceptron(*(n.Layers[0]));
    printf("\n\n");
    for(int i = 0; i<n.nb_layer-2;i++){
        printf("Couche N°%d (de %d neuronnes):\n",i+1,n.Layers[0]->nb_neuronnes);
        display_perceptron(*(n.Layers[i+1]));
        printf("\n\n");
    }
    printf("Couche de sortie :\n");
    display_perceptron(*(n.Layers[n.nb_layer-1]));
    
}

void free_network(Reseau *n){
    if (n == NULL) return;
    for(int i = 0;i<n->nb_layer;i++){
        free_layer(n->Layers[i]);
    }
    free(n->Layers);
    free(n);
}

Couche *new_layer(int dim, double taux, int nb_neuronnes, int act){
    Couche *n_perceptron = malloc(sizeof(Couche));

    n_perceptron->b = 0;
    n_perceptron->dim = dim;
    n_perceptron->taux = taux;
    n_perceptron->nb_neuronnes = nb_neuronnes;

    double *biais = malloc(sizeof(double)*nb_neuronnes);

    for(int i = 0; i<nb_neuronnes; i++){
        biais[i]=0;
    }

    n_perceptron->b=biais;


    double **poids = malloc(sizeof(double*)*nb_neuronnes);

    for(int i = 0; i<nb_neuronnes; i++){
        double *p = malloc(sizeof(double)*dim);

        double scale = (act == ACT_SOFTMAX) ? sqrt(1.0 / dim) : sqrt(3.0 / dim);
        for(int j = 0; j<dim; j++){
            p[j] = ((double)rand() / RAND_MAX * 2.0 - 1.0) * scale;
        }

        poids[i]=p;
    }

    n_perceptron->poids=poids;

    n_perceptron->act=act;

    return n_perceptron;
};


void free_layer(Couche *p){
    if (p == NULL) return;
    int nb_neuronnes = p->nb_neuronnes;
    for(int i = 0;i<nb_neuronnes;i++){
        free(p->poids[i]);
    }
    free(p->b);
    free(p->poids);
    free(p);
};

void display_perceptron(Couche p){
    printf("Dim : %d\n",p.dim);
    for(int j = 0; j<p.nb_neuronnes;j++){
        double b = p.b[j];
        int dim = p.dim;
        printf("Perceptron N°%d\nBiais : %.2f\n[\n    ",j+1,b);
        for(int i = 0; i<dim; i++){
            printf("%.2f, ",p.poids[j][i]);
        }
        printf("\n]\n\n");
    }
};

double* prediction(Modele *m, int indice_couche, double* inputs) {
    Couche *c = m->net->Layers[indice_couche];

    for (int j = 0; j < c->nb_neuronnes; j++) {
        double z = c->b[j]; // Biais
        for (int i = 0; i < c->dim; i++) z += c->poids[j][i] * inputs[i];
        m->a[indice_couche][j] = z;
    }
    if(c->act == ACT_SOFTMAX){
        softmax(m->a[indice_couche], c->nb_neuronnes);
    }else{
        for(int j = 0; j < c->nb_neuronnes; j++) m->a[indice_couche][j] = tanh(m->a[indice_couche][j]);
    }
    return m->a[indice_couche];
}

double *forward_modele(Modele *m, int *ctx){
    int d = m->voc->d, N = m->N, NL = m->NL;

    // fenêtre plate : les NL derniers tokens, mis bout à bout (comme avant, mais sur NL tokens)
    for (int k = 0; k < NL; k++)
        for (int j = 0; j < d; j++)
            m->x[k*d + j] = m->voc->emb[ctx[N - NL + k]][j];

    // attention : lit les N tokens, produit c (da valeurs), rangé à la suite
    if (m->att) {
        attention_forward(m->att, m->voc->emb, ctx);
        memcpy(m->x + NL*d, m->att->c, m->att->da * sizeof(double));
    }

    Reseau *net = m->net;
    double *inputs = m->x;
    for(int i = 0; i<net->nb_layer;i++){
        prediction(m,i,inputs);
        inputs = m->a[i];
    }

    return m->a[net->nb_layer - 1];
}

int argmax_proba(const double *p, int V){
    int best = 0;
    for (int k = 1; k < V; k++) if (p[k] > p[best]) best = k;
    return best;
}

double calc_perte(Modele *m, const Texte *t, int pas){   // pas = 1 <=> tous les exemples
    double L = 0;
    int c = 0;
    for (int pos = m->N; pos < t->n; pos += pas) {
        int *ctx = t->tok + pos - m->N;
        double *p = forward_modele(m, ctx);   // contexte = N indices avant pos
        double q = p[t->tok[pos]];            // probabilité du vrai caractère

        if (q < 1e-12) q = 1e-12;                          // évite ln(0)
        L -= log(q);
        c++;
    }
    return (double)(L / c);
}

void generer_f(Modele *m, int longueur, double temperature, const int *amorce, FILE *o){
    int N = m->N, V = m->voc->V;
    const Tokenizer *tk = m->voc->tk;
    int nl = tk->base_id['\n'], consec = 0;
    int *ctx = malloc(N * sizeof(int));
    double *q = malloc(V * sizeof(double));
    for (int i = 0; i < N; i++) ctx[i] = amorce[i];

    for (int s = 0; s < longueur; s++) {
        double *p = forward_modele(m, ctx);
        double somme = 0;
        for (int k = 0; k < V; k++) { q[k] = pow(p[k], 1.0 / temperature); somme += q[k]; }
        double r = ((double)rand() / RAND_MAX) * somme, cumul = 0;
        int c = V - 1;
        for (int k = 0; k < V; k++) { cumul += q[k]; if (r <= cumul) { c = k; break; } }

        fwrite(tk->str[c], 1, tk->len[c], o);                      // le token tiré, en octets
        for (int i = 0; i < N - 1; i++) ctx[i] = ctx[i + 1];
        ctx[N - 1] = c;

        if (c == nl) { if (++consec == 2) break; }        // "\n\n" = fin de réponse
        else consec = 0;
    }
    fputc('\n', o);
    free(ctx); free(q);
}

void generer(Modele *m, int longueur, double temperature, const int *amorce){
    generer_f(m, longueur, temperature, amorce, stdout);
}

double update_modele(Modele *m, int *ctx, int cible) {
    Reseau *net = m->net;
    int L = net->nb_layer, N = m->N, NL = m->NL, d = m->voc->d;


    double *p = forward_modele(m, ctx);
    double perte = -log(fmax(p[cible], 1e-12));

    // delta de sortie
    int V = net->Layers[L-1]->nb_neuronnes;
    for (int k = 0; k < V; k++) m->delta[L-1][k] = p[k] - (k == cible ? 1.0 : 0.0);
    
    // deltas des couches cachées (les poids n'ont pas encore changé)
    for (int l = L-2; l >= 0; l--) {
        Couche *cur = net->Layers[l], *next = net->Layers[l+1];
        double *dl = m->delta[l];
        for (int j = 0; j < cur->nb_neuronnes; j++) dl[j] = 0.0;
        for (int k = 0; k < next->nb_neuronnes; k++) {
            const double dk = m->delta[l+1][k];
            const double *w = next->poids[k];
            for (int j = 0; j < cur->nb_neuronnes; j++) dl[j] += w[j] * dk;
        }
        for (int j = 0; j < cur->nb_neuronnes; j++) {
            double a = m->a[l][j];
            dl[j] *= 1.0 - a * a;
        }
    }

    Couche *c0 = net->Layers[0];
    for (int i = 0; i < c0->dim; i++) m->dx[i] = 0.0;
    for (int j = 0; j < c0->nb_neuronnes; j++) {
        const double dj = m->delta[0][j];
        const double *w = c0->poids[j];
        for (int i = 0; i < c0->dim; i++) m->dx[i] += w[i] * dj;
    }

    // poids et biais de toutes les couches
    for (int l = 0; l < L; l++) {
        Couche *c = net->Layers[l];
        const double *in = (l == 0) ? m->x : m->a[l-1];
        for (int j = 0; j < c->nb_neuronnes; j++) {
            double dl = c->taux * m->delta[l][j];
            for (int i = 0; i < c->dim; i++) c->poids[j][i] -= dl * in[i];
            c->b[j] -= dl;
        }
    }

    // embeddings de la fenêtre plate : chaque position k modifie la ligne de son token
    double lr = c0->taux;
    for (int k = 0; k < NL; k++)
        for (int j = 0; j < d; j++)
            m->voc->emb[ctx[N - NL + k]][j] -= lr * m->dx[k*d + j];

    // attention : dx[NL*d ..] est le gradient sur c (dc)
    if (m->att) {
        attention_backward(m->att, m->dx + NL*d);          // gradients (aucun poids ne bouge)
        attention_step(m->att, lr * LR_ATT);               // Wq, Wk, Wv, P
        for (int j = 0; j < N; j++)                        // embeddings lus par l'attention (les N tokens)
            for (int i = 0; i < d; i++)
                m->voc->emb[ctx[j]][i] -= lr * m->att->dE[j][i];
    }

    return perte;
}

void displayPerfs(Modele *m, const Texte *t){
    double Lt = calc_perte(m, t, 1);
    printf("perte train=%.4f perplexite val=%.2f\n",Lt, exp(Lt));
}
void train_modele(Modele *m, const Texte *train, const Texte *val, int epoques, double taux0, char *savepath, int NbDisplayPerEpoque){

    char best_path[512], last_path[512], log_path[512];
    snprintf(best_path, sizeof best_path, "%s/best.txt", savepath);
    snprintf(last_path, sizeof last_path, "%s/last.txt", savepath);
    snprintf(log_path,  sizeof log_path,  "%s/log.txt", savepath);

    FILE *log_file = fopen(log_path, "ab");
    if (log_file == NULL) { perror(log_path); return; }

    // Réglages
    const int   VSTRIDE        = 10;     // sous-échantillon fixe de val pour toutes les décisions
    const double TOL_ROLLBACK   = 0.01;  // retour au meilleur si val > best * (1 + tol)
    const double DECAY_ROLLBACK = 0.7;   // lr *= 0.7 après un retour
    const int   PATIENCE       = 8;      // le cosinus décroit déjà : le plateau n'est qu'un filet
    const double DECAY_PLATEAU  = 0.7;
    const double LR_SCALE_MIN   = 0.25;  // le lr ne tombe jamais sous 25 % du cosinus

    double somme_train = 0; long n_train = 0;

    m->nbTraining = m->nbTraining + 1;
    m->version = m->version + 0.1;

    int N = m->N;
    int ni = train->n - N;
    if (NbDisplayPerEpoque < 1) NbDisplayPerEpoque = 1;
    int modDisplayNi = ni / NbDisplayPerEpoque;
    if (modDisplayNi < 1) modDisplayNi = 1;
    int *pos = malloc(ni * sizeof(int));
    for (int i = 0; i < ni; i++) pos[i] = N + i;

    int epoques_initial = m->nbEpoque;
    int maxEpoques = epoques + m->nbEpoque;

    // État de la run declare hors boucl
    long total = (long)epoques * ni, step = 0;
    double lr = taux0, lr_scale = 1.0;
    int sans_amelio = 0;
    double meilleure = calc_perte(m, val, VSTRIDE);
    sauver_modele(m, best_path);     // best.txt = modèle de départ, cohérent avec 'meilleure'

    printf("%d epoques, perte val de depart (stride %d) = %.4f\n", epoques, VSTRIDE, meilleure);

    for (int e = epoques_initial; e < maxEpoques; e++) {

        for (int i = ni - 1; i > 0; i--) {                // Fisher-Yates
            int j = rand() % (i + 1);
            int tmp = pos[i]; pos[i] = pos[j]; pos[j] = tmp;
        }

        for (int i = 0; i < ni; i++, step++) {
            lr = lr_scale * taux0 * (0.02 + 0.98 * 0.5 * (1.0 + cos(3.14159265 * (double)step / (double)total)));
            for (int l = 0; l < m->net->nb_layer; l++) m->net->Layers[l]->taux = lr;

            int t = pos[i];
            somme_train += update_modele(m, train->tok + t - N, train->tok[t]);
            n_train++;

            if ((i + 1) % modDisplayNi == 0 || i == ni - 1) {
                if (i == ni - 1) m->nbEpoque = m->nbEpoque + 1;

                double perte_train = somme_train / n_train;
                somme_train = 0;
                n_train = 0;
                double perte_val   = calc_perte(m, val, VSTRIDE);
                const char *evt = "";

                if (perte_val < meilleure) {
                    meilleure = perte_val;
                    sans_amelio = 0;
                    sauver_modele(m, best_path);
                    evt = "NOUVEAU MEILLEUR -> best.txt";

                } else if (perte_val > meilleure * (1.0 + TOL_ROLLBACK)) {
                    Modele *b = charger_modele(best_path);
                    if (b != NULL) {
                        for (int l = 0; l < m->net->nb_layer; l++) {
                            Couche *c = m->net->Layers[l], *cb = b->net->Layers[l];
                            for (int j = 0; j < c->nb_neuronnes; j++) {
                                memcpy(c->poids[j], cb->poids[j], c->dim * sizeof(double));
                                c->b[j] = cb->b[j];
                            }
                        }
                        for (int k = 0; k < m->voc->V; k++)
                            memcpy(m->voc->emb[k], b->voc->emb[k], m->voc->d * sizeof(double));
                        if (m->att && b->att) attention_copie(m->att, b->att);   // sinon on restaure le MLP mais pas l'attention

                        Reseau *bn = b->net; Vocab *bv = b->voc;
                        free_modele(b); free_network(bn); free_vocab(bv);
                        evt = "ROLLBACK -> retour au meilleur modele, lr reduit";
                    } else {
                        evt = "ROLLBACK impossible (best.txt illisible)";
                    }
                    lr_scale *= DECAY_ROLLBACK;
                    sans_amelio = 0;

                } else if (++sans_amelio >= PATIENCE) {
                    lr_scale *= DECAY_PLATEAU;
                    sans_amelio = 0;
                    evt = "plateau -> lr reduit";
                }
                if (lr_scale < LR_SCALE_MIN) lr_scale = LR_SCALE_MIN;

                sauver_modele(m, last_path);

                writelog(log_file, m->name);
                fprintf(log_file, "epoque %d / %d ; i : %d / %d ; lr=%.10f perte train=%.4f val=%.4f perplexite val=%.2f ; best=%.4f [%s]\n\n",
                        e, maxEpoques - 1, i + 1, ni, lr, perte_train, perte_val, exp(perte_val), meilleure, evt);
                fflush(log_file);
                printf("e=%d %d/%d lr=%.10f val=%.4f best=%.4f %s\n", e, i + 1, ni, lr, perte_val, meilleure, evt);
                fflush(stdout);
            }
        }

        // Fin d'époque : juste un échantillon de texte (le dernier contrôle a déjà tout logué)
        writelog(log_file, m->name);
        bpe_decode(m->voc->tk, val->tok, m->N, log_file);
        generer_f(m, 300, 0.7, val->tok, log_file);
        fflush(log_file);
    }

    fclose(log_file);
    free(pos);
}

void encoder_amorce(const Vocab *voc, const char *texte, int N, int *out){
    if (voc == NULL || texte == NULL || out == NULL || N <= 0) return;
    long len = (long)strlen(texte);
    int *tmp = malloc((size_t)(len + 1) * sizeof(int));
    long nt = bpe_encode(voc->tk, (const unsigned char *)texte, len, tmp);
    int nl = voc->tk->base_id['\n'];
    int pad = (nl >= 0) ? nl : 0;
    for (int i = 0; i < N; i++) {
        long idx = nt - N + i;
        out[i] = (idx >= 0) ? tmp[idx] : pad;
    }
    free(tmp);
}

// Debug : pour une fenêtre ctx (N tokens), affiche ce que lit l'attention (poids p, un par token)
void afficher_attention(Modele *m, int *ctx){
    if (m->att == NULL) { printf("(modele sans attention)\n"); return; }
    forward_modele(m, ctx);
    const Tokenizer *tk = m->voc->tk;
    for (int h = 0; h < m->att->nh; h++) {
        printf("tete %d\n", h);
        for (int j = 0; j < m->N; j++) {
            const unsigned char *str = tk->str[ctx[j]];
            int len = tk->len[ctx[j]];
            printf("%3d  %.3f  [", j, (double)m->att->p[h][j]);
            for (int i = 0; i < len; i++) { if (str[i] == '\n') printf("\\n"); else putchar(str[i]); }
            printf("]\n");
        }
    }
}