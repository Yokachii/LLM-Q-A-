#include "../include/perceptron.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <errno.h>
#include <sys/stat.h>


void softmax(float *z, int n){
    float m = z[0];
    for (int i = 1; i < n; i++) if (z[i] > m) m = z[i];     // plus grand logit

    float somme = 0.0f;
    for (int i = 0; i < n; i++) {
        z[i] = expf(z[i] - m);                               // stable : exposant <= 0
        somme += z[i];
    }
    for (int i = 0; i < n; i++) z[i] /= somme;               // la somme des sorties vaut 1
}

Modele *new_modele(int n, Vocab *voc, Reseau *net){

    if (net->Layers[0]->dim != n * voc->d || net->Layers[net->nb_layer - 1]->nb_neuronnes != voc->V) {
        fprintf(stderr, "Erreur : dimensions du réseau incompatibles -> Changez le réseau\n");
        return NULL;
    }

    Modele *m = malloc(sizeof(Modele));
    
    m->N=n;
    m->voc=voc;
    m->net=net;
    m->x=malloc(sizeof(float)*n*voc->d);
    m->name=malloc(sizeof(char)*1024);
    m->dx=malloc(sizeof(float)*n*voc->d);
    m->a=malloc(sizeof(float*)*net->nb_layer);
    m->delta=malloc(sizeof(float*)*net->nb_layer);

    m->nbEpoque=0;
    m->nbTraining=0;
    m->version=0;

    for(int i = 0; i<net->nb_layer;i++){
        Couche *l = net->Layers[i];
        m->a[i]=malloc(sizeof(float)*l->nb_neuronnes);
        m->delta[i]=malloc(sizeof(float)*l->nb_neuronnes);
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
    free(m);          // ne libère ni voc ni net
}

Reseau *new_network(int nb_couche_cache, int nb_neuronnes_ch, float taux, int dimE, int dimO){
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

Couche *new_layer(int dim, float taux, int nb_neuronnes, int act){
    Couche *n_perceptron = malloc(sizeof(Couche));

    n_perceptron->b = 0;
    n_perceptron->dim = dim;
    n_perceptron->taux = taux;
    n_perceptron->nb_neuronnes = nb_neuronnes;

    float *biais = malloc(sizeof(float)*nb_neuronnes);

    for(int i = 0; i<nb_neuronnes; i++){
        biais[i]=0;
    }

    n_perceptron->b=biais;


    float **poids = malloc(sizeof(float*)*nb_neuronnes);

    for(int i = 0; i<nb_neuronnes; i++){
        float *p = malloc(sizeof(float)*dim);

        float scale = (act == ACT_SOFTMAX) ? sqrtf(1.0f / dim) : sqrtf(3.0f / dim);
        for(int j = 0; j<dim; j++){
            p[j] = ((float)rand() / RAND_MAX * 2.0f - 1.0f) * scale;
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
        float b = p.b[j];
        int dim = p.dim;
        printf("Perceptron N°%d\nBiais : %.2f\n[\n    ",j+1,b);
        for(int i = 0; i<dim; i++){
            printf("%.2f, ",p.poids[j][i]);
        }
        printf("\n]\n\n");
    }
};

float* prediction(Modele *m, int indice_couche, float* inputs) {
    Couche *c = m->net->Layers[indice_couche];

    for (int j = 0; j < c->nb_neuronnes; j++) {
        float z = c->b[j]; // Biais
        for (int i = 0; i < c->dim; i++) z += c->poids[j][i] * inputs[i];
        m->a[indice_couche][j] = z;
    }
    if(c->act == ACT_SOFTMAX){
        softmax(m->a[indice_couche], c->nb_neuronnes);
    }else{
        for(int j = 0; j < c->nb_neuronnes; j++) m->a[indice_couche][j] = tanhf(m->a[indice_couche][j]);
    }
    return m->a[indice_couche];
}

float *forward_modele(Modele *m, int *ctx){
    int d = m->voc->d;

    for (int k = 0; k < m->N; k++)
        for (int j = 0; j < d; j++)
            m->x[k*d + j] = m->voc->emb[ctx[k]][j];

    Reseau *net = m->net;
    float *inputs = m->x;
    for(int i = 0; i<net->nb_layer;i++){
        prediction(m,i,inputs);
        inputs = m->a[i];
    }

    return m->a[net->nb_layer - 1];
}

int argmax_proba(const float *p, int V){
    int best = 0;
    for (int k = 1; k < V; k++) if (p[k] > p[best]) best = k;
    return best;
}

float calc_perte(Modele *m, const Texte *t, int pas){   // pas = 1 <=> tous les exemples
    double L = 0;
    int c = 0;
    for (int pos = m->N; pos < t->n; pos += pas) {
        int *ctx = t->tok + pos - m->N;
        float *p = forward_modele(m, ctx);   // contexte = N indices avant pos
        float q = p[t->tok[pos]];            // probabilité du vrai caractère

        if (q < 1e-12f) q = 1e-12f;                          // évite ln(0)
        L -= log(q);
        c++;
    }
    return (float)(L / c);
}

void generer(Modele *m, int longueur, float temperature, const int *amorce){
    int N = m->N, V = m->voc->V;
    int *ctx = malloc(N * sizeof(int));
    double *q = malloc(V * sizeof(double));

    // Création du ctx initial
    for (int i = 0; i < N; i++) { ctx[i] = amorce[i]; putchar(m->voc->dic_inv[ctx[i]]); }

    

    for (int s = 0; s < longueur; s++) {
        float *p = forward_modele(m, ctx);
        double somme = 0;
        for (int k = 0; k < V; k++) { q[k] = pow(p[k], 1.0 / temperature); somme += q[k]; }
        
        double r = ((double)rand() / RAND_MAX) * somme, cumul = 0;
        int c = V - 1;
        for (int k = 0; k < V; k++) { cumul += q[k]; if (r <= cumul) { c = k; break; } }
        putchar(m->voc->dic_inv[c]);                    // indice -> caractère
        for (int i = 0; i < N - 1; i++) ctx[i] = ctx[i + 1];   // la fenêtre glisse
        ctx[N - 1] = c;
    }


    putchar('\n');
    free(ctx); free(q);
}

void generer_f(Modele *m, int longueur, float temperature, const int *amorce, FILE *o){
    int N = m->N, V = m->voc->V;
    int *ctx = malloc(N * sizeof(int));
    double *q = malloc(V * sizeof(double));

    // Création du ctx initial
    for (int i = 0; i < N; i++) { ctx[i] = amorce[i]; fprintf(o,"%c",m->voc->dic_inv[ctx[i]]); }

    for (int s = 0; s < longueur; s++) {
        float *p = forward_modele(m, ctx);
        double somme = 0;
        for (int k = 0; k < V; k++) { q[k] = pow(p[k], 1.0 / temperature); somme += q[k]; }
        double r = ((double)rand() / RAND_MAX) * somme, cumul = 0;
        int c = V - 1;
        for (int k = 0; k < V; k++) { cumul += q[k]; if (r <= cumul) { c = k; break; } }
        fprintf(o,"%c",m->voc->dic_inv[c]);                    // indice -> caractère
        for (int i = 0; i < N - 1; i++) ctx[i] = ctx[i + 1];   // la fenêtre glisse
        ctx[N - 1] = c;
    }


    fprintf(o,"\n");
    free(ctx); free(q);
}

void update_modele(Modele *m, int *ctx, int cible) {
    Reseau *net = m->net;
    int L = net->nb_layer, N = m->N, d = m->voc->d;
    float *p = forward_modele(m, ctx);


    // delta de sortie
    int V = net->Layers[L-1]->nb_neuronnes;
    for (int k = 0; k < V; k++) m->delta[L-1][k] = p[k] - (k == cible ? 1.0f : 0.0f);
    
    // deltas des couches cachées (les poids n'ont pas encore changé)
    for (int l = L-2; l >= 0; l--) {
        Couche *cur = net->Layers[l], *next = net->Layers[l+1];
        float *dl = m->delta[l];
        for (int j = 0; j < cur->nb_neuronnes; j++) dl[j] = 0.0f;
        for (int k = 0; k < next->nb_neuronnes; k++) {
            const float dk = m->delta[l+1][k];
            const float *w = next->poids[k];
            for (int j = 0; j < cur->nb_neuronnes; j++) dl[j] += w[j] * dk;
        }
        for (int j = 0; j < cur->nb_neuronnes; j++) {
            float a = m->a[l][j];
            dl[j] *= 1.0f - a * a;
        }
    }

    Couche *c0 = net->Layers[0];
    for (int i = 0; i < c0->dim; i++) m->dx[i] = 0.0f;
    for (int j = 0; j < c0->nb_neuronnes; j++) {
        const float dj = m->delta[0][j];
        const float *w = c0->poids[j];
        for (int i = 0; i < c0->dim; i++) m->dx[i] += w[i] * dj;
    }
    
    
    // // gradient par rapport à l'entrée : AVANT de modifier les poids de la couche 0
    // Couche *c0 = net->Layers[0];
    // for (int i = 0; i < c0->dim; i++) {
    //     float s = 0;
    //     for (int j = 0; j < c0->nb_neuronnes; j++) s += c0->poids[j][i] * m->delta[0][j];
    //     m->dx[i] = s;
    // }

    // poids et biais de toutes les couches
    for (int l = 0; l < L; l++) {
        Couche *c = net->Layers[l];
        const float *in = (l == 0) ? m->x : m->a[l-1];
        for (int j = 0; j < c->nb_neuronnes; j++) {
            float dl = c->taux * m->delta[l][j];
            for (int i = 0; i < c->dim; i++) c->poids[j][i] -= dl * in[i];
            c->b[j] -= dl;
        }
    }

    // embeddings : chaque position k modifie la ligne de son caractère
    float lr = c0->taux;
    for (int k = 0; k < N; k++)
        for (int j = 0; j < d; j++)
            m->voc->emb[ctx[k]][j] -= lr * m->dx[k*d + j];
}

void displayPerfs(Modele *m, const Texte *t){
    float Lt = calc_perte(m, t, 1);
    printf("perte train=%.4f perplexite val=%.2f\n",Lt, expf(Lt));
}

void train_modele(Modele *m, const Texte *train, const Texte *val, int epoques, float taux0, char *savepath, int NbDisplayPerEpoque){

    char best_path[512], last_path[512], log_path[512];
    snprintf(best_path, sizeof best_path, "%s/best.txt", savepath);
    snprintf(last_path, sizeof last_path, "%s/last.txt", savepath);
    snprintf(log_path,  sizeof log_path,  "%s/log.txt", savepath);

    FILE *log_file = fopen(log_path,"ab");

    // Réglages
    const int   VSTRIDE        = 10;     // sous-échantillon fixe de val pour toutes les décisions
    const float TOL_ROLLBACK   = 0.01f;  // retour au meilleur si val > best * (1 + tol)
    const float DECAY_ROLLBACK = 0.7f;   // lr *= 0.7 après un retour
    const int   PATIENCE       = 3;      // contrôles sans amélioration avant de baisser le lr
    const float DECAY_PLATEAU  = 0.5f;


    m->nbTraining=m->nbTraining+1;
    m->version=m->version+0.1;

    int N = m->N;      // Taille du ctx
    int ni = train->n - N; // Taille du texte - taille ctx -> nombre d'incrementation possible avant de depasser
    int modDisplayNi = (int)ni/NbDisplayPerEpoque;
    int *pos = malloc(ni * sizeof(int));
    for (int i = 0; i < ni; i++) pos[i] = N + i;

    float meilleure = calc_perte(m, val, 1);

    int epoques_initial = m->nbEpoque;
    int maxEpoques = epoques + m->nbEpoque;

    printf("%d epoques\n",epoques);

    for (int e = epoques_initial; e < maxEpoques; e++) {
        const int VSTRIDE = 10;
        float meilleure = calc_perte(m, val, VSTRIDE);   // même sous-échantillon que les contrôles
        long total = (long)epoques * ni, step = 0;
        float lr = taux0, lr_scale = 1.0f;
        int sans_amelio = 0;

        for (int i = ni - 1; i > 0; i--) {                // Fisher-Yates
            int j = rand() % (i + 1);
            int tmp = pos[i]; pos[i] = pos[j]; pos[j] = tmp;
        }
        for (int i = 0; i < ni; i++, step++) {
            lr = lr_scale * taux0 * (0.02f + 0.98f * 0.5f * (1.0f + cosf(3.14159265f * (float)step / (float)total)));
            for (int l = 0; l < m->net->nb_layer; l++) m->net->Layers[l]->taux = lr;

            int t = pos[i];
            update_modele(m, train->tok + t - N, train->tok[t]);

            if ((i + 1) % modDisplayNi == 0 || i == ni - 1) {
                if (i == ni - 1) m->nbEpoque = m->nbEpoque + 1;
                float perte_train = calc_perte(m, train, 20);
                float perte_val   = calc_perte(m, val, VSTRIDE);
                const char *evt = "";

                if (perte_val < meilleure) {
                    meilleure = perte_val;
                    sans_amelio = 0;
                    sauver_modele(m, best_path);
                    evt = "NOUVEAU MEILLEUR -> best.txt";

                } else if (perte_val > meilleure * (1.0f + TOL_ROLLBACK)) {
                    // RETOUR au meilleur modèle : on relit best.txt dans un modèle temporaire
                    Modele *b = charger_modele(best_path);
                    if (b != NULL) {
                        for (int l = 0; l < m->net->nb_layer; l++) {
                            Couche *c = m->net->Layers[l], *cb = b->net->Layers[l];
                            for (int j = 0; j < c->nb_neuronnes; j++) {
                                memcpy(c->poids[j], cb->poids[j], c->dim * sizeof(float));
                                c->b[j] = cb->b[j];
                            }
                        }
                        for (int k = 0; k < m->voc->V; k++)
                            memcpy(m->voc->emb[k], b->voc->emb[k], m->voc->d * sizeof(float));

                        Reseau *bn = b->net; Vocab *bv = b->voc;
                        free_modele(b); free_network(bn); free_vocab(bv);

                        lr_scale *= DECAY_ROLLBACK;
                        evt = "ROLLBACK -> retour au meilleur modele, lr reduit";
                    } else {
                        evt = "ROLLBACK impossible (best.txt illisible)";
                    }
                    sans_amelio = 0;

                } else if (++sans_amelio >= PATIENCE) {
                    lr_scale *= DECAY_PLATEAU;
                    sans_amelio = 0;
                    evt = "plateau -> lr reduit";
                }

                sauver_modele(m, last_path);              // état courant (après rollback éventuel)

                writelog(log_file, m->name);
                fprintf(log_file, "epoque %d / %d ; i : %d / %d ; lr=%.5f perte train=%.4f val=%.4f perplexite val=%.2f ; best=%.4f [%s]\n\n",
                        e, maxEpoques - 1, i + 1, ni, lr, perte_train, perte_val, expf(perte_val), meilleure, evt);
                fflush(log_file);
                printf("e=%d %d/%d val=%.4f best=%.4f %s\n", e, i + 1, ni, perte_val, meilleure, evt);
                fflush(stdout);
            }
        }

        m->nbEpoque=m->nbEpoque+1;

        float perte_train = calc_perte(m, train, 1);
        float perte_val = calc_perte(m, val, 1);
        float perplexite_val = expf(perte_val);
        writelog(log_file,m->name);
        fprintf(log_file,"epoque %d / %d ; lr=%.4f perte train=%.4f val=%.4f perplexite val=%.2f\n\n\n",e,maxEpoques - 1, lr, perte_train, perte_val, perplexite_val);
        fflush(log_file);
        generer_f(m,500,0.5,val->tok,log_file);

        if((perte_val < meilleure)){
            meilleure = perte_val;
            sauver_modele(m, best_path);
        }

    }

    free(pos);
}

void encoder_amorce(const Vocab *voc, const char *texte, int N, int *out){
    if (voc == NULL || texte == NULL || out == NULL || N <= 0) return;

    int pad = (voc->dic[(unsigned char)' '] >= 0) ? voc->dic[(unsigned char)' '] : 0;
    int len = (int)strlen(texte);
    
    for (int i = 0; i < N; i++) {
        int idx = len - N + i;
        int token = (idx >= 0) ? voc->dic[(unsigned char)texte[idx]] : pad;
        out[i] = (token >= 0) ? token : pad;
    }
}