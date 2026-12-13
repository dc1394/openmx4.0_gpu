/* Repartition the concatenated real-space density slabs without loading
   a global grid. The old files remain readable until every new slab and
   the five-field marker have been written and checked. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "openmx_restart_layout.h"
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    char *dest, *stage, *backup;
    int saved, installed;
} Change;
typedef struct {
    Change *items;
    size_t count, capacity;
    char folder[PATH_MAX];
} Journal;

static void finish(Journal *j,int success)
{
    while (j->count) {
        Change *c=&j->items[--j->count];
        if (c->installed && !success) remove(c->dest);
        if (c->saved) {
            if (success) remove(c->backup);
            else if (rename(c->backup,c->dest))
                fprintf(stderr,"Restart rollback failed. Recover %s from %s\n",c->dest,c->backup);
        }
        if (c->stage) remove(c->stage);
        free(c->stage);
        free(c->dest);
        free(c->backup);
    }
    free(j->items);
    rmdir(j->folder);
}

static Change *prepare(Journal *j,const char *path)
{
    if (j->count==j->capacity) {
        size_t n=j->capacity ? j->capacity*2 : 16;
        if (n<j->capacity || n>SIZE_MAX/sizeof(Change)) return NULL;
        Change *items=(Change*)realloc(j->items,n*sizeof(Change));
        if (!items) return NULL;
        j->items=items;
        j->capacity=n;
    }
    Change *c=&j->items[j->count++];
    char name[PATH_MAX+32];
    c->saved=c->installed=0;
    c->dest=strdup(path);
    snprintf(name,sizeof(name),"%s/%zu.new",j->folder,j->count);
    c->stage=strdup(name);
    snprintf(name,sizeof(name),"%s/%zu.old",j->folder,j->count);
    c->backup=strdup(name);
    return c->stage && c->backup && c->dest ? c : NULL;
}

static int install(Journal *j)
{
    for (size_t i=0;i<j->count;i++) {
        Change *c=&j->items[i];
        struct stat st;
        if (!lstat(c->dest,&st)) {
            if (!S_ISREG(st.st_mode) || rename(c->dest,c->backup)) return 0;
            c->saved=1;
        } else if (errno!=ENOENT) return 0;
        if (c->stage) {
            if (rename(c->stage,c->dest)) return 0;
            c->installed=1;
        }
    }
    return 1;
}

static void filename(char *path,const char *prefix,int spin,int rank,int index)
{
    if (spin<0) snprintf(path,PATH_MAX,"%s.adrst%d",prefix,rank);
    else snprintf(path,PATH_MAX,"%s.crst%d_%d_%d",prefix,spin,rank,index);
}

/* ceil(rank * planes / ranks) without an overflowing rank * planes. */
static uint64_t first_plane(int rank,int ranks,uint64_t planes)
{
    return (planes/ranks)*rank + ((planes%ranks)*rank+ranks-1)/ranks;
}

static int stage_grid(Journal *j,const char *prefix,int spin,int index,
                      int old,int ranks,uint64_t planes,int nz)
{
    char path[PATH_MAX];
    double buf[8192];
    FILE *in=NULL,*out=NULL;
    uint64_t available=0;
    int src=0;
    filename(path,prefix,spin,0,index);
    /* A new run may have fewer history entries than the requested depth. */
    if (access(path,F_OK) && errno==ENOENT && (index>0 || spin<0)) return 1;
    for (int dst=0;dst<ranks;++dst) {
        uint64_t need=(first_plane(dst+1,ranks,planes)-first_plane(dst,ranks,planes))*nz;
        filename(path,prefix,spin,dst,index);
        Change *c=prepare(j,path);
        if (!c || !(out=fopen(c->stage,"wb"))) goto fail;
        while (need) {
            if (!available) {
                if (src>=old) goto fail;
                available=(first_plane(src+1,old,planes)-first_plane(src,old,planes))*nz;
                filename(path,prefix,spin,src++,index);
                if (!available) continue;
                if (!(in=fopen(path,"rb"))) goto fail;
            }
            size_t n=sizeof(buf)/sizeof(*buf);
            if (n>need) n=(size_t)need;
            if (n>available) n=(size_t)available;
            if (fread(buf,sizeof(double),n,in)!=n || fwrite(buf,sizeof(double),n,out)!=n) goto fail;
            available-=n;
            need-=n;
            if (!available) {
                if (fgetc(in)!=EOF || ferror(in)) goto fail;
                fclose(in);
                in=NULL;
            }
        }
        if (fclose(out)) return 0;
        out=NULL;
    }
    for (int id=ranks;id<old;id++) {
        filename(path,prefix,spin,id,index);
        Change *c=prepare(j,path);
        if (!c) goto fail;
        free(c->stage);
        c->stage=NULL;
    }
    return 1;
fail:
    if (in) fclose(in);
    if (out) fclose(out);
    return 0;
}

int openmx_restart_marker(const char *check,int data[5])
{
    char line[256];
    if (!check || !data) return -1;
    FILE *fp=fopen(check,"r");
    if (!fp) return errno==ENOENT ? 0 : -1;
    int valid=fgets(line,sizeof(line),fp)!=NULL && fgetc(fp)==EOF && !ferror(fp);
    fclose(fp);
    if (!valid) return -1;
    char *p=line,*end;
    for (int i=0;i<5;i++) {
        if (i && !strspn(p," \t\r\n")) return -1;
        errno=0;
        long x=strtol(p,&end,10);
        if (errno || p==end || x<(i==4?0:1) || x>INT_MAX) return -1;
        data[i]=(int)x;
        p=end;
    }
    if (p[strspn(p," \t\r\n")] || (data[4]!=0 && data[4]!=1 && data[4]!=3)) return -1;
    return 1;
}

int openmx_restart_layout(const char *prefix,int ranks,int history,int *spin,int collinear)
{
    char check[PATH_MAX];
    int data[5];
    if (!prefix || strlen(prefix)>PATH_MAX-64 || !spin || ranks<1 || history<1) return -1;
    snprintf(check,sizeof(check),"%s.crst_check",prefix);
    FILE *fp;
    int result=openmx_restart_marker(check,data);
    if (result!=1) return result;
    if (collinear && data[4]==3) return -1;
    *spin=data[4];
    const int old=data[0],nz=data[3];
    const uint64_t planes=(uint64_t)data[1]*data[2];
    if (planes>INT64_MAX/sizeof(double)/nz) return -1;
    if (ranks==old) return 1;
    Journal j={0};
    snprintf(j.folder,sizeof(j.folder),"%s.remap.XXXXXX",prefix);
    if (!mkdtemp(j.folder)) return -1;
    int ok=1;
    for (int s=0;s<=*spin && ok;s++)
        for (int i=0;i<history && ok;i++)
            ok=stage_grid(&j,prefix,s,i,old,ranks,planes,nz);
    if (ok) ok=stage_grid(&j,prefix,-1,0,old,ranks,planes,nz);
    if (ok) {
        Change *marker=prepare(&j,check);
        if (!marker || !(fp=fopen(marker->stage,"w"))) ok=0;
        else {
            ok=fprintf(fp,"%d %d %d %d %d\n",ranks,data[1],data[2],nz,*spin)>0;
            if (fclose(fp)) ok=0;
        }
    }
    if (ok) ok=install(&j);
    finish(&j,ok);
    return ok ? 1 : -1;
}
