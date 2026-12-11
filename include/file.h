#ifndef FILE_H
#define FILE_H
#include "./dataset.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <errno.h>
#include <sys/stat.h>

int writelog(FILE *log_path, char *name);

long getFileSize(FILE* fp);

int creer_dossier(const char *dir);

int sauver_modele(const Modele *m, char *chemin);

Modele *charger_modele(const char *chemin);    // NULL si le fichier est invalide





#endif