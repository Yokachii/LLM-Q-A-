#include "../include/file.h"
#include "../include/dataset.h"
#include "../include/perceptron.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <errno.h>
#include <sys/stat.h>

int writelog(FILE *log_path, char *name){
    time_t maintenant = time(NULL);
    struct tm *info_locale = localtime(&maintenant);
    char buffer[64];
    strftime(buffer, sizeof(buffer), "%d/%m/%Y %H:%M:%S", info_locale);

    fprintf(log_path,"%s/%s:",buffer,name);

    return 1;
};

int creer_dossier(const char *dir){
    char tmp[512];
    snprintf(tmp, sizeof tmp, "%s", dir);
    for (char *p = tmp + 1; *p; p++)
        if (*p == '/') { *p = '\0'; mkdir(tmp, 0755); *p = '/'; }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { perror("mkdir"); return -1; }
    return 0;
}

long getFileSize(FILE* fp)
{
   long size = 0;
   fseek(fp, 0, SEEK_END);
   size = ftell(fp);
   fseek(fp, 0, SEEK_SET);
   return size;
}

static void chemin_tokenizer(const char *chemin_modele, char *out, size_t n){
    snprintf(out, n, "%s", chemin_modele);
    char *slash = strrchr(out, '/');
    if (slash) snprintf(slash + 1, n - (size_t)(slash + 1 - out), "tokenizer.txt");
    else       snprintf(out, n, "tokenizer.txt");
}

// ---- Attention : écriture / lecture d'une matrice (lignes x cols, ligne par ligne, sur une seule ligne de texte)
static void ecrire_mat(FILE *f, const char *nom, double **M, int lignes, int cols){
    fprintf(f, "%s : (", nom);
    for (int r = 0; r < lignes; r++)
        for (int i = 0; i < cols; i++)
            fprintf(f, (r == 0 && i == 0) ? "%.8g" : ",%.8g", (double)M[r][i]);
    fprintf(f, ")\n");
}

// Cherche "\nnom : (" à partir de s, lit lignes*cols nombres. Renvoie le pointeur après ')' ou NULL.
static char *lire_mat(char *s, const char *nom, double **M, int lignes, int cols){
    char motif[32];
    snprintf(motif, sizeof motif, "\n%s : (", nom);
    char *q = strstr(s, motif);
    if (q == NULL) return NULL;
    q += strlen(motif);
    for (int r = 0; r < lignes; r++)
        for (int i = 0; i < cols; i++) {
            char *fin;
            M[r][i] = strtod(q, &fin);
            if (fin == q) return NULL;
            q = fin;
            if (!(r == lignes - 1 && i == cols - 1)) { if (*q != ',') return NULL; q++; }
        }
    return (*q == ')') ? q + 1 : NULL;
}

// Lit la section "# Attention" : NL toujours, et l'attention seulement si da > 0.
// Renvoie 1 si tout est lisible, 0 sinon. Range NL dans *NL_out et l'attention (ou NULL) dans *att_out.
static int lire_attention(char *sec, int N, int d, int *NL_out, Attention **att_out){
    int NL = 0, da = 0, nh = 1, nq = 1;
    char *t1 = strstr(sec, "NL : "), *t2 = strstr(sec, "da : ");
    if (!t1 || !t2 || sscanf(t1 + 5, "%d", &NL) != 1 || sscanf(t2 + 5, "%d", &da) != 1) return 0;
    if (NL < 1 || NL > N || da < 0) return 0;
    *NL_out = NL;
    *att_out = NULL;
    if (da == 0) return 1;                                    // fenêtre plate seule, sans attention
    char *t3 = strstr(sec, "nh : "), *t4 = strstr(sec, "nq : ");
    if (!t3 || !t4 || sscanf(t3 + 5, "%d", &nh) != 1 || sscanf(t4 + 5, "%d", &nq) != 1) return 0;
    Attention *a = new_attention(N, d, da, nh, nq);
    if (a == NULL) return 0;
    char *q = sec;
    if (!(q = lire_mat(q, "Wq", a->Wq, da, nq * d)) || !(q = lire_mat(q, "Wk", a->Wk, da, d)) ||
        !(q = lire_mat(q, "Wv", a->Wv, da, d))      || !(q = lire_mat(q, "P",  a->P,  N,  d))) {
        free_attention(a);
        return 0;
    }
    *att_out = a;
    return 1;
}

int sauver_modele(const Modele *m, char *chemin){
    if (chemin == NULL) {
        fprintf(stderr, "Erreur : chemin de sauvegarde invalide\n");
        return -1;
    }

    FILE *file = fopen(chemin, "wb");

    if (file == NULL) {
        perror("Erreur ouverture");
        return -1;
    }

    fprintf(file, "N : %d\n",m->N);
    fprintf(file, "nbEpoque : %d\n",m->nbEpoque);
    fprintf(file, "nbTraining : %d\n",m->nbTraining);
    fprintf(file, "version : %f\n",m->version);

    Reseau *net = m->net;
    fprintf(file, "nb_layer : %d\n",net->nb_layer);

    fprintf(file, "# Couche i : act;dim;taux;nb_neuronnes;(b1,b2,...,bn);({w1,...,wn},{w1,...,wn},...,{w1,...,wn})\n");

    for(int i = 0; i<net->nb_layer;i++){
        Couche *c = net->Layers[i];
        int dim = c->dim;

        fprintf(file, "Couche %d : %d;%d;%f;%d;(",i,c->act,c->dim,c->taux,c->nb_neuronnes);
        for(int i = 0; i<c->nb_neuronnes;i++){
            if(i==0) fprintf(file,"%.8g",c->b[i]);
            else fprintf(file,",%.8g",c->b[i]);
        }
        fprintf(file,");(");
        for(int i = 0; i<c->nb_neuronnes;i++){
            if(i==0) fprintf(file,"{");
            else fprintf(file,",{");
            
            for(int j = 0; j<dim; j++){
                if(j==0) fprintf(file,"%.8g",c->poids[i][j]);
                else fprintf(file,",%.8g",c->poids[i][j]);
            }

            fprintf(file,"}");
        }
        fprintf(file,")\n");
    }

    fprintf(file, "# Vocab\n");

    Vocab *voc = m->voc;

    fprintf(file, "d : %d\n",voc->d);
    fprintf(file, "V : %d\n",voc->V);

    fprintf(file, "emb : (");
    for(int i = 0; i<voc->V;i++){
        if(i==0) fprintf(file,"{");
        else fprintf(file,",{");
        
        for(int j = 0; j<voc->d; j++){
            double value = voc->emb[i][j];
            if(j==0) fprintf(file,"%.8g",value);
            else fprintf(file,",%.8g",value);
        }

        fprintf(file,"}");
    }
    fprintf(file,")\n");

    fprintf(file, "# Attention\nNL : %d\nda : %d\n", m->NL, m->att ? m->att->da : 0);   // NL est sauvé même sans attention
    if (m->att) {
        Attention *a = m->att;
        fprintf(file, "nh : %d\nnq : %d\n", a->nh, a->nq);
        ecrire_mat(file, "Wq", a->Wq, a->da, a->nq * voc->d);
        ecrire_mat(file, "Wk", a->Wk, a->da, voc->d);
        ecrire_mat(file, "Wv", a->Wv, a->da, voc->d);
        ecrire_mat(file, "P",  a->P,  m->N,  voc->d);
    }

    if (fclose(file) != 0) {
        perror("Erreur");
        return -1;
    }

    char tkp[600];
    chemin_tokenizer(chemin, tkp, sizeof tkp);
    if (bpe_save(m->voc->tk, tkp) != 0) return -1;

    return 0;
}

static char *read_entire_file(const char *chemin, size_t *total_size) {
    FILE *f = fopen(chemin, "rb");
    if (f == NULL) return NULL;

    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long size = ftell(f);
    if (size < 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);

    char *buffer = malloc((size_t)size + 1U);
    if (buffer == NULL) {
        fclose(f);
        return NULL;
    }

    size_t read_count = fread(buffer, 1, (size_t)size, f);
    fclose(f);
    if (read_count != (size_t)size) {
        free(buffer);
        return NULL;
    }

    buffer[size] = '\0';
    if (total_size != NULL) *total_size = (size_t)size;
    return buffer;
}

Modele *charger_modele(const char *chemin){
    printf("path : %s\n",chemin);
    if (chemin == NULL) return NULL;

    size_t size = 0;
    char *buffer = read_entire_file(chemin, &size);
    if (buffer == NULL) return NULL;

    char *p = buffer;
    int N = 0, nbEpoque = 0, nbTraining = 0, nb_layer = 0, V = 0, d = 0;
    double version = 0.0;

    char *tag = strstr(p, "N : ");
    if (tag == NULL || sscanf(tag + 4, "%d", &N) != 1) {
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free(buffer);
        return NULL;
    }
    p++;

    tag = strstr(p, "nbEpoque : ");
    if (tag == NULL || sscanf(tag + 11, "%d", &nbEpoque) != 1) {
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free(buffer);
        return NULL;
    }
    p++;

    tag = strstr(p, "nbTraining : ");
    if (tag == NULL || sscanf(tag + 13, "%d", &nbTraining) != 1) {
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free(buffer);
        return NULL;
    }
    p++;

    tag = strstr(p, "version : ");
    if (tag == NULL || sscanf(tag + 10, "%lf", &version) != 1) {
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free(buffer);
        return NULL;
    }
    p++;

    tag = strstr(p, "nb_layer : ");
    if (tag == NULL || sscanf(tag + 11, "%d", &nb_layer) != 1) {
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free(buffer);
        return NULL;
    }
    p++;

    while (*p == '#') {
        p = strchr(p, '\n');
        if (p == NULL) {
            free(buffer);
            return NULL;
        }
        p++;
    }

    Reseau *net = malloc(sizeof(Reseau));
    if (net == NULL) {
        free(buffer);
        return NULL;
    }
    net->nb_layer = nb_layer;
    net->Layers = calloc((size_t)nb_layer, sizeof(Couche *));
    if (net->Layers == NULL) {
        free(net);
        free(buffer);
        return NULL;
    }

    for (int l = 0; l < nb_layer; l++) {
        char *layer_tag = strstr(p, "Couche ");
        if (layer_tag == NULL) {
            free_network(net);
            free(buffer);
            return NULL;
        }
        int expected = 0;
        if (sscanf(layer_tag, "Couche %d :", &expected) != 1 || expected != l) {
            free_network(net);
            free(buffer);
            return NULL;
        }

        char *line_end = strchr(layer_tag, '\n');
        if (line_end == NULL) {
            free_network(net);
            free(buffer);
            return NULL;
        }

        char *rest = strchr(layer_tag, ':');
        if (rest == NULL) {
            free_network(net);
            free(buffer);
            return NULL;
        }
        rest++;

        char *after = rest;
        long act = strtol(after, &after, 10);
        if (*after != ';') {
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        long dim = strtol(after, &after, 10);
        if (*after != ';') {
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        double taux = strtod(after, &after);
        if (*after != ';') {
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        long nb_neuronnes = strtol(after, &after, 10);
        if (*after != ';') {
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        Couche *c = malloc(sizeof(Couche));
        if (c == NULL) {
            free_network(net);
            free(buffer);
            return NULL;
        }

        c->act = (int)act;
        c->dim = (int)dim;
        c->taux = taux;
        c->nb_neuronnes = (int)nb_neuronnes;
        c->b = malloc(sizeof(double) * (size_t)c->nb_neuronnes);
        c->poids = malloc(sizeof(double *) * (size_t)c->nb_neuronnes);
        if (c->b == NULL || c->poids == NULL) {
            free(c->b);
            free(c->poids);
            free(c);
            free_network(net);
            free(buffer);
            return NULL;
        }

        if (*after != '(') {
            free(c->b);
            free(c->poids);
            free(c);
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        for (int j = 0; j < c->nb_neuronnes; j++) {
            c->b[j] = strtod(after, &after);
            if (j + 1 < c->nb_neuronnes) {
                while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
                if (*after != ',') {
                    free(c->b);
                    free(c->poids);
                    free(c);
                    free_network(net);
                    free(buffer);
                    return NULL;
                }
                after++;
            }
        }

        while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
        if (*after != ')') {
            free(c->b);
            free(c->poids);
            free(c);
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
        if (*after != ';') {
            free(c->b);
            free(c->poids);
            free(c);
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;
        while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
        if (*after != '(') {
            free(c->b);
            free(c->poids);
            free(c);
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        for (int j = 0; j < c->nb_neuronnes; j++) {
            c->poids[j] = malloc(sizeof(double) * (size_t)c->dim);
            if (c->poids[j] == NULL) {
                for (int k = 0; k < j; k++) free(c->poids[k]);
                free(c->b);
                free(c->poids);
                free(c);
                free_network(net);
                free(buffer);
                return NULL;
            }

            while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
            if (*after != '{') {
                free(c->poids[j]);
                for (int k = 0; k < j; k++) free(c->poids[k]);
                free(c->b);
                free(c->poids);
                free(c);
                free_network(net);
                free(buffer);
                return NULL;
            }
            after++;

            for (int i = 0; i < c->dim; i++) {
                c->poids[j][i] = strtod(after, &after);
                if (i + 1 < c->dim) {
                    while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
                    if (*after != ',') {
                        free(c->poids[j]);
                        for (int k = 0; k < j; k++) free(c->poids[k]);
                        free(c->b);
                        free(c->poids);
                        free(c);
                        free_network(net);
                        free(buffer);
                        return NULL;
                    }
                    after++;
                }
            }

            while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
            if (*after != '}') {
                free(c->poids[j]);
                for (int k = 0; k < j; k++) free(c->poids[k]);
                free(c->b);
                free(c->poids);
                free(c);
                free_network(net);
                free(buffer);
                return NULL;
            }
            after++;

            if (j + 1 < c->nb_neuronnes) {
                while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
                if (*after != ',') {
                    free(c->poids[j]);
                    for (int k = 0; k < j; k++) free(c->poids[k]);
                    free(c->b);
                    free(c->poids);
                    free(c);
                    free_network(net);
                    free(buffer);
                    return NULL;
                }
                after++;
            }
        }

        while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r') after++;
        if (*after != ')') {
            for (int j = 0; j < c->nb_neuronnes; j++) free(c->poids[j]);
            free(c->b);
            free(c->poids);
            free(c);
            free_network(net);
            free(buffer);
            return NULL;
        }
        after++;

        net->Layers[l] = c;
        p = line_end + 1;
    }

    tag = strstr(p, "# Vocab");
    if (tag == NULL) {
        free_network(net);
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free_network(net);
        free(buffer);
        return NULL;
    }
    p++;

    tag = strstr(p, "d : ");
    if (tag == NULL || sscanf(tag + 4, "%d", &d) != 1) {
        free_network(net);
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free_network(net);
        free(buffer);
        return NULL;
    }
    p++;

    tag = strstr(p, "V : ");
    if (tag == NULL || sscanf(tag + 4, "%d", &V) != 1) {
        free_network(net);
        free(buffer);
        return NULL;
    }
    p = strchr(tag, '\n');
    if (p == NULL) {
        free_network(net);
        free(buffer);
        return NULL;
    }
    p++;

    Vocab *voc = malloc(sizeof(Vocab));
    
    if (voc == NULL) {
        free_network(net);
        free(buffer);
        return NULL;
    }
    voc->tk = NULL;
    voc->V = V;
    voc->d = d;
    voc->emb = calloc((size_t)V, sizeof(double *));
    if (voc->emb == NULL) {
        free(voc->emb);
        free(voc);
        free_network(net);
        free(buffer);
        return NULL;
    }

    tag = strstr(p, "emb : (");
    if (tag == NULL) {
        free_vocab(voc);
        free_network(net);
        free(buffer);
        return NULL;
    }
    p = tag + strlen("emb : (");
    for (int i = 0; i < V; i++) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p != '{') {
            free_vocab(voc);
            free_network(net);
            free(buffer);
            return NULL;
        }
        p++;
        voc->emb[i] = malloc(sizeof(double) * (size_t)d);
        if (voc->emb[i] == NULL) {
            free_vocab(voc);
            free_network(net);
            free(buffer);
            return NULL;
        }
        for (int j = 0; j < d; j++) {
            voc->emb[i][j] = strtod(p, &p);
            if (j + 1 < d) {
                while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
                if (*p != ',') {
                    free_vocab(voc);
                    free_network(net);
                    free(buffer);
                    return NULL;
                }
                p++;
            }
        }
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (*p != '}') {
            free_vocab(voc);
            free_network(net);
            free(buffer);
            return NULL;
        }
        p++;
        if (i + 1 < V) {
            while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
            if (*p != ',') {
                free_vocab(voc);
                free_network(net);
                free(buffer);
                return NULL;
            }
            p++;
        }
    }

    // section attention (absente des anciens fichiers : le modèle reste alors sans attention)
    int NL = N;
    Attention *att = NULL;
    char *sec = strstr(p, "# Attention");
    if (sec != NULL) {
        if (!lire_attention(sec, N, d, &NL, &att)) {
            fprintf(stderr, "Erreur : section attention illisible\n");
            free_vocab(voc);
            free_network(net);
            free(buffer);
            return NULL;
        }
    }
    if (net->Layers[0]->dim != NL * d + (att ? att->da : 0)) {
        fprintf(stderr, "Erreur : dimension de la couche 0 incompatible avec NL et da\n");
        free_attention(att);
        free_vocab(voc);
        free_network(net);
        free(buffer);
        return NULL;
    }

    free(buffer);

    char tkp[600];
    chemin_tokenizer(chemin, tkp, sizeof tkp);
    voc->tk = bpe_load(tkp);
    if (voc->tk == NULL || voc->tk->V != V) {
        fprintf(stderr, "Erreur : tokenizer '%s' absent ou incompatible (V=%d attendu)\n", tkp, V);
        free_attention(att);
        free_vocab(voc);
        free_network(net);
        return NULL;
    }

    Modele *m = malloc(sizeof(Modele));
    if (m == NULL) {
        free_attention(att);
        free_vocab(voc);
        free_network(net);
        return NULL;
    }

    m->N = N;
    m->NL = NL;
    m->att = att;
    m->name = calloc(1024, 1);
    m->voc = voc;
    m->net = net;
    m->nbEpoque = nbEpoque;
    m->nbTraining = nbTraining;
    m->version = version;

    m->x = malloc(sizeof(double) * (size_t)net->Layers[0]->dim);     // NL*d + da (et plus N*d)
    m->dx = malloc(sizeof(double) * (size_t)net->Layers[0]->dim);
    m->a = malloc(sizeof(double *) * (size_t)net->nb_layer);
    m->delta = malloc(sizeof(double *) * (size_t)net->nb_layer);
    if (m->x == NULL || m->dx == NULL || m->a == NULL || m->delta == NULL) {
        free_modele(m);
        free_vocab(voc);
        free_network(net);
        return NULL;
    }

    for (int i = 0; i < net->nb_layer; i++) {
        m->a[i] = malloc(sizeof(double) * (size_t)net->Layers[i]->nb_neuronnes);
        m->delta[i] = malloc(sizeof(double) * (size_t)net->Layers[i]->nb_neuronnes);
        if (m->a[i] == NULL || m->delta[i] == NULL) {
            for (int j = 0; j < i; j++) {
                free(m->a[j]);
                free(m->delta[j]);
            }
            free(m->a);
            free(m->delta);
            free(m->x);
            free(m->dx);
            free(m);
            free_vocab(voc);
            free_network(net);
            return NULL;
        }
    }

    return m;
}