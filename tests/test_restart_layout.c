/* Exercise the production slab reader and transactional installer on disk. */
#define _POSIX_C_SOURCE 200809L
#include "openmx_restart_layout.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "line %d: %s\n", __LINE__, #test); exit(1); } } while (0)

static void marker(const char *text)
{
    FILE *fp=fopen("s.crst_check","w");
    CHECK(fp && fputs(text,fp)>=0 && !fclose(fp));
}

static void slabs(int ranks, int write_data)
{
    /* Five planes, two samples per plane. Include empty owners and an
       absent older history slot. The atomic density uses a different name. */
    for (int s=-1; s<=1; ++s) {
        for (int i=0; i<(s<0?1:2); ++i) {
            for (int id=0; id<ranks; ++id) {
                char name[80];
                if (s<0) snprintf(name,sizeof(name),"s.adrst%d",id);
                else snprintf(name,sizeof(name),"s.crst%d_%d_%d",s,id,i);
                FILE *fp=fopen(name, write_data?"wb":"rb");
                CHECK(fp);
                int first=(id*5+ranks-1)/ranks, last=((id+1)*5+ranks-1)/ranks;
                for (int j=first*2; j<last*2; ++j) {
                    double sample=100*s+20*i+j, actual;
                    if (write_data) CHECK(fwrite(&sample,sizeof(sample),1,fp)==1);
                    else CHECK(fread(&actual,sizeof(actual),1,fp)==1 && actual==sample);
                }
                if (!write_data) CHECK(fgetc(fp)==EOF && !ferror(fp));
                CHECK(!fclose(fp));
            }
        }
    }
}

int main(void)
{
    char dir[]="/tmp/openmx-slab-XXXXXX";
    int spin=-1;
    CHECK(mkdtemp(dir) && !chdir(dir));
    CHECK(openmx_restart_layout("s",2,3,&spin,0)==0);
    const char *bad[]={"2 1 5 2", "2 1 5 2 2","2 0 5 2 0","2 1 5 2 1 junk","2 1 5 2 3",
                       "2 2147483647 2147483647 3 1","2 1 5 2+1","2 1 5 2 1\nextra"};
    for (size_t i=0; i<sizeof(bad)/sizeof(*bad); ++i) {
        marker(bad[i]);
        CHECK(openmx_restart_layout("s",2,3,&spin,1)<0);
    }
    marker("2 1 5 2 1");
    CHECK(openmx_restart_layout("s",3,3,&spin,0)<0);
    slabs(2,1);
    CHECK(!truncate("s.crst1_1_0",1));
    CHECK(openmx_restart_layout("s",3,3,&spin,0)<0);
    slabs(2,1);
    /* Fail midway through installation. Earlier destinations must roll back. */
    CHECK(!mkdir("s.crst1_2_0",0700));
    CHECK(openmx_restart_layout("s",3,3,&spin,0)<0);
    CHECK(!rmdir("s.crst1_2_0"));
    slabs(2,0);
    CHECK(access("s.crst0_2_0",F_OK)!=0);
    const int layouts[]={3,7,2,1};
    for (size_t i=0; i<sizeof(layouts)/sizeof(*layouts); ++i) {
        CHECK(openmx_restart_layout("s",layouts[i],3,&spin,0)==1 && spin==1);
        slabs(layouts[i],0);
    }
    CHECK(!unlink("s.adrst0") && !unlink("s.crst_check"));
    for (int s=0; s<2; ++s) for (int i=0; i<2; ++i) {
        char file[64];
        snprintf(file,sizeof(file),"s.crst%d_0_%d",s,i);
        CHECK(!unlink(file));
    }
    CHECK(!chdir("/") && !rmdir(dir));
    return 0;
}
