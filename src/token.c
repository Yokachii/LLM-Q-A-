#include "../include/token.h"
#include <stdlib.h>
#include <string.h>

static void build_rank(Tokenizer *t){
    size_t V = (size_t)t->V;
    t->rank = malloc(V * V * sizeof(int)); // rank est de V*V car pour chaque token on peut lui associer n'importe quel autre
    for (size_t i = 0; i < V * V; i++) t->rank[i] = -1; // set tout à -1 car pas encore définie par defaut
    for (int k = 0; k < t->nb_merges; k++) t->rank[(size_t)t->ml[k] * V + t->mr[k]] = k; // rank[id('a')*V + id('b')] = id('ab')
}

Tokenizer *bpe_train(const unsigned char *txt, long n, int V_cible){ // Texte donné pour crée le vocab en token, taille du text, taille de vocab souhaité
    if (txt == NULL || n <= 0) return NULL;

    Tokenizer *t = calloc(1, sizeof(Tokenizer));
    int vu[256] = {0};
    for (long i = 0; i < n; i++) vu[txt[i]] = 1; // Tout les charactères présent dans le texte à 1
    for (int b = 0; b < 256; b++) t->base_id[b] = vu[b] ? t->nb_base++ : -1;

    int B = t->nb_base;
    if (V_cible < B) V_cible = B;
    int nm = V_cible - B; // nombre de token à "créer"

    t->ml = malloc((nm > 0 ? nm : 1) * sizeof(int));
    t->mr = malloc((nm > 0 ? nm : 1) * sizeof(int));
    t->str = calloc(V_cible, sizeof(unsigned char *)); // Alloue un tableau de pointeur vers char de taille V_cibles
    t->len = calloc(V_cible, sizeof(int)); // Alloue un tableau d'int de taille V_cibles
    for (int b = 0; b < 256; b++) {
        int id = t->base_id[b];
        if (id < 0) continue;
        t->str[id] = malloc(1);
        t->str[id][0] = (unsigned char)b;
        t->len[id] = 1;
    } // on remplie le debut des valeurs avec les token de base (char simple)

    int *seq = malloc(n * sizeof(int));
    for (long i = 0; i < n; i++) seq[i] = t->base_id[txt[i]]; // seq contient le text sous forme d'id
    long m = n;
    int nl = t->base_id['\n']; // le retour à la ligne n'est jamais fusionné, on stock son code pour faciliter les choses
    int *cnt = calloc((size_t)V_cible * V_cible, sizeof(int)); // on compte le nombre d'occurence des paire de token

    for (int k = 0; k < nm; k++) {
        // compte des paires adjacentes
        for (long i = 0; i < m - 1; i++) {
            int a = seq[i], b = seq[i + 1];
            if (a == nl || b == nl) continue;
            cnt[(size_t)a * V_cible + b]++;
        }
        // paire la plus fréquente (au moins 2 occurrences)
        int best = 1, best_a = -1, best_b = -1;
        for (long i = 0; i < m - 1; i++) {
            int a = seq[i], b = seq[i + 1];
            if (a == nl || b == nl) continue;
            int c = cnt[(size_t)a * V_cible + b];
            if (c > best) { best = c; best_a = a; best_b = b; }
        }
        // remise à zéro des compteurs utilisés
        for (long i = 0; i < m - 1; i++) cnt[(size_t)seq[i] * V_cible + seq[i + 1]] = 0;
        if (best_a < 0) break;

        // nouveau token = concaténation des deux
        int id = B + k;
        t->ml[k] = best_a; t->mr[k] = best_b;
        t->len[id] = t->len[best_a] + t->len[best_b];
        t->str[id] = malloc(t->len[id]); // alloc de la taille total des deux token fusionné
        memcpy(t->str[id], t->str[best_a], t->len[best_a]);
        memcpy(t->str[id] + t->len[best_a], t->str[best_b], t->len[best_b]);
        t->nb_merges = k + 1;

        // remplacement dans la séquence
        long j = 0;
        for (long i = 0; i < m; ) {
            if (i < m - 1 && seq[i] == best_a && seq[i + 1] == best_b) { seq[j++] = id; i += 2; }
            else seq[j++] = seq[i++];
        }
        m = j;

        if (k == 0 || (k + 1) % 250 == 0)
            fprintf(stderr, "fusion %d/%d : %d occurrences, texte = %ld tokens\n", k + 1, nm, best, m);
    }

    free(cnt); free(seq);
    t->V = B + t->nb_merges;
    build_rank(t);
    return t;
}

// Applique les fusions sur un segment (ids de base) : à chaque tour, on fusionne la paire de plus petit rang.
static long encode_segment(const Tokenizer *t, int *seq, long L){
    int V = t->V;
    while (L > 1) {
        int best = -1;
        for (long i = 0; i + 1 < L; i++) {
            int r = t->rank[(size_t)seq[i] * V + seq[i + 1]];
            if (r >= 0 && (best < 0 || r < best)) best = r;
        }
        if (best < 0) break;
        int a = t->ml[best], b = t->mr[best], id = t->nb_base + best;
        long j = 0;
        for (long i = 0; i < L; ) {
            if (i + 1 < L && seq[i] == a && seq[i + 1] == b) { seq[j++] = id; i += 2; }
            else seq[j++] = seq[i++];
        }
        L = j;
    }
    return L;
}

long bpe_encode(const Tokenizer *t, const unsigned char *txt, long n, int *out){
    int nl = t->base_id['\n'];
    long pos = 0, i = 0, inconnus = 0;
    while (i < n) {
        if (nl >= 0 && txt[i] == '\n') { out[pos++] = nl; i++; continue; }
        int *seg = out + pos;
        long L = 0;
        while (i < n && !(nl >= 0 && txt[i] == '\n')) {
            int id = t->base_id[txt[i]];
            if (id >= 0) seg[L++] = id; else inconnus++;
            i++;
        }
        pos += encode_segment(t, seg, L);
    }
    if (inconnus > 0) fprintf(stderr, "Attention : %ld octets hors vocabulaire ignorés\n", inconnus);
    return pos;
}

void bpe_decode(const Tokenizer *t, const int *tok, long n, FILE *o){
    for (long i = 0; i < n; i++) fwrite(t->str[tok[i]], 1, t->len[tok[i]], o);
}

void bpe_decode_o(const Tokenizer *t, const int *tok, long n){
    for (long i = 0; i < n; i++) printf("tok : %.*s\n", t->len[tok[i]], t->str[tok[i]]);
}

int bpe_save(const Tokenizer *t, const char *path){
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return -1; }
    fprintf(f, "BPE %d %d\n", t->nb_base, t->nb_merges);
    for (int b = 0; b < 256; b++) if (t->base_id[b] >= 0) fprintf(f, "%d ", b);
    fprintf(f, "\n");
    for (int k = 0; k < t->nb_merges; k++) fprintf(f, "%d %d\n", t->ml[k], t->mr[k]);
    return fclose(f);
}

void bpe_free(Tokenizer *t){
    if (t == NULL) return;
    if (t->str) for (int i = 0; i < t->V; i++) free(t->str[i]);
    free(t->str); free(t->len); free(t->ml); free(t->mr); free(t->rank);
    free(t);
}

Tokenizer *bpe_load(const char *path){
    FILE *f = fopen(path, "r");
    if (!f) return NULL;
    Tokenizer *t = calloc(1, sizeof(Tokenizer));
    if (fscanf(f, "BPE %d %d", &t->nb_base, &t->nb_merges) != 2 || t->nb_base < 1 || t->nb_merges < 0) goto erreur;

    t->V = t->nb_base + t->nb_merges;
    for (int i = 0; i < 256; i++) t->base_id[i] = -1;
    t->str = calloc(t->V, sizeof(unsigned char *));
    t->len = calloc(t->V, sizeof(int));
    t->ml = malloc((t->nb_merges > 0 ? t->nb_merges : 1) * sizeof(int));
    t->mr = malloc((t->nb_merges > 0 ? t->nb_merges : 1) * sizeof(int));

    for (int i = 0; i < t->nb_base; i++) {
        int b;
        if (fscanf(f, "%d", &b) != 1 || b < 0 || b > 255) goto erreur;
        t->base_id[b] = i;
        t->str[i] = malloc(1);
        t->str[i][0] = (unsigned char)b;
        t->len[i] = 1;
    }
    for (int k = 0; k < t->nb_merges; k++) {
        int id = t->nb_base + k;
        if (fscanf(f, "%d %d", &t->ml[k], &t->mr[k]) != 2) goto erreur;
        int a = t->ml[k], b = t->mr[k];
        if (a < 0 || b < 0 || a >= id || b >= id) goto erreur;
        t->len[id] = t->len[a] + t->len[b];
        t->str[id] = malloc(t->len[id]);
        memcpy(t->str[id], t->str[a], t->len[a]);
        memcpy(t->str[id] + t->len[a], t->str[b], t->len[b]);
    }
    fclose(f);
    build_rank(t);
    return t;

erreur:
    fclose(f);
    bpe_free(t);
    return NULL;
}

void display_token(Tokenizer *t){
    for (int j = 0; j<t->nb_base+t->nb_merges; j++){
        bpe_decode_o(t,&j,1);
    }
}