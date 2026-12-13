#ifndef OPENMX_INPUTTOOLS_H
#define OPENMX_INPUTTOOLS_H
#include <stdio.h>
int input_string_n(const char *key, char *ret, size_t capacity, const char *defval);
int input_stringv_n(const char *key, int nret, char **ret, size_t capacity, char **defval);
int input_open(const  char *fname);
int input_close();
int input_cmpstring( char *str,  int *ret, int nvals,  char **strval,  int *ivals);
int input_logical(const char *key, int *ret,const  int defval);
int input_int(const char *key, int *ret, const int defval);
int input_double(const char *key, double *ret, const double defval);
int input_string(const char *key, char *ret,const char *defval);
int input_stringv(const char *key,const int nret, char **ret, char  **defval);
int input_doublev(const char *key,const int nret, double *ret, double *defval);
int input_intv(const char *key,const int nret, int *ret, int *defval)
;
FILE *input_find(const char *key);
int input_last(const char *key);
int input_string2int(const char *key, int *ret,int nvals,  char **strval,  int *ivals);
int input_errorCount();
/* the keyword-file stack behind this API, for the io package's block readers */
typedef struct OpenMXKeywordFiles OpenMXKeywordFiles;
OpenMXKeywordFiles *input_keyword_files(void);

#endif
