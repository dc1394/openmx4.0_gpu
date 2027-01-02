#ifndef OPENMX_CONVERSION_H
#define OPENMX_CONVERSION_H

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int openmx_ends_with(const char *name, const char *extension)
{
  size_t n=strlen(name), k=strlen(extension);
  return n>k && strcmp(name+n-k,extension)==0;
}

/* Stage output in the destination directory. Never replace a directory,
   symbolic link, special file, or a file the caller cannot write. */
static inline FILE *openmx_stage_output(const char *out, char **path)
{
  struct stat st;
  const int exists=lstat(out,&st)==0;
  if (exists ? (!S_ISREG(st.st_mode) || access(out,W_OK)!=0) : errno!=ENOENT) return NULL;
  char *tmp=malloc(strlen(out)+sizeof(".XXXXXX"));
  if (!tmp) return NULL;
  sprintf(tmp,"%s.XXXXXX",out);
  int fd=mkstemp(tmp);
  if (fd>=0) {
    FILE *fp=fdopen(fd,"w");
    if (fp) {
      *path=tmp;
      return fp;
    }
    close(fd);
    unlink(tmp);
  }
  free(tmp);
  return NULL;
}

static inline int openmx_finish_output(FILE *fp, char *tmp, const char *out, int ok)
{
  if (ferror(fp)) ok=0;
  if (fclose(fp)!=0) ok=0;
  if (!ok || rename(tmp,out)!=0) {
    unlink(tmp);
    ok=0;
  }
  free(tmp);
  return ok;
}

/* bin2txt removes the source only after a complete conversion and a
   successful close. A malformed record must leave both files intact. */
static inline int openmx_convert_file(const char *name, const char *extension,
                                      const char *replacement, int remove_input,
                                      int (*convert)(FILE *,FILE *))
{
  if (!openmx_ends_with(name,extension)) return 0;
  const size_t prefix=strlen(name)-strlen(extension);
  char *out=malloc(prefix+strlen(replacement)+1);
  if (!out) return 0;
  memcpy(out,name,prefix);
  strcpy(out+prefix,replacement);
  char *tmp=NULL;
  FILE *in=fopen(name,"rb");
  FILE *staged=in ? openmx_stage_output(out,&tmp) : NULL;
  int ok=staged && convert(in,staged);
  if (in) {
    if (remove_input && fgetc(in)!=EOF) ok=0;
    if (ferror(in)) ok=0;
    if (fclose(in)!=0) ok=0;
  }
  if (staged) ok=openmx_finish_output(staged,tmp,out,ok);
  if (ok && remove_input && remove(name)!=0) {
    perror(name);
    ok=0;
  }
  if (!ok) fprintf(stderr,"Failed to convert %s. Check input records and output path.\n",name);
  free(out);
  return ok;
}

#endif
