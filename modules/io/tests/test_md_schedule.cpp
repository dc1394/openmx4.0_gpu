#include <openmx/io/md_schedule.h>

#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr char path[]="io-test-md-schedule.dat";
void require(bool value,const char* message) {
  if (!value) throw std::runtime_error(message);
}

int parse(const std::string& text, OpenMXIoMDControl control, OpenMXIoMDSchedule& out) {
  std::ofstream(path,std::ios::binary)<<text;
  std::unique_ptr<OpenMXKeywordFiles,decltype(&openmx_io_keyword_files_destroy)>
      files(openmx_io_keyword_files_create(1,nullptr),openmx_io_keyword_files_destroy);
  require(files && openmx_io_open(files.get(),path)==1,"test input not readable");
  char message[128];
  const int status=openmx_io_read_md_schedule(files.get(),control,&out,message,sizeof(message));
  require((status<0)==(*message!='\0'),"diagnostic and status differ");
  return status;
}

void schedules() {
  OpenMXIoMDSchedule out{};
  const std::string data=
    "<md.tempcontrol\r\n 2  # count\r\n  2 1 3e2 .5  # step, period, K, retention\r\n"
    " 9 2 450.5 0.25\r\nMD.TempControl>\r\n"
    "<MD.CellPressureControl\n2\n 0 -5\n 10.0 +5.25 # GPa\nMD.CellPressureControl>\n";
  require(parse(data,OPENMX_IO_MD_VELOCITY_SCALING,out)==1,"velocity schedule rejected");
  require(out.count==2 && out.points[0].value==300 && out.points[0].interval==1 &&
          out.points[1].step==9 && out.points[1].retention==0.25,"velocity control values");
  require(parse(data,OPENMX_IO_MD_PRESSURE,out)==1,"pressure schedule rejected");
  require(out.count==2 && out.points[0].step==0 && out.points[0].value==-5 &&
          out.points[1].value==5.25 && !out.points[1].interval,"pressure conversion or stale fields");
  require(parse("<MD.TempControl\n2 1 100.5  2.5 200\nMD.TempControl>\n",
                OPENMX_IO_MD_THERMOSTAT,out)==1 && out.points[1].step==2.5,"two-column thermostat");
  auto rejected=[&](std::string body,OpenMXIoMDControl mode) {
    const bool pressure=mode==OPENMX_IO_MD_PRESSURE;
    const std::string name=pressure ? "MD.CellPressureControl" : "MD.TempControl";
    require(parse("<"+name+"\n"+body+"\n"+name+">\n",mode,out)==-1,"invalid schedule accepted");
    require(out.count==2 && out.points[0].value==100.5 && out.points[1].step==2.5,
            "partial schedule published");
  };
  for (const char* body : {"0","30","99999999999","2\n1 300\n2 3OO","1\n1 -5","1\n1 inf",
                           "2\n5 100\n5 200","1\n1 300\n2 400","2\n1 300"})
    rejected(body,OPENMX_IO_MD_THERMOSTAT);
  for (const char* body : {"1\n3 0 200 0.5","1\n3 -2 200 .5","1\n2.25 2 200 .5",
                           "1\n3 99999999999 200 1","1\n3 1 200 .5x"})
    rejected(body,OPENMX_IO_MD_VELOCITY_SCALING);
  for (const char* body : {"1\n-1 0","1\n1.5 2","1\n2147483648 1","1\n10 nan","2\n2 100\n1 10"})
    rejected(body,OPENMX_IO_MD_PRESSURE);
  require(parse("<MD.TempControl\n1\n1 300\n",OPENMX_IO_MD_THERMOSTAT,out)==-1,"missing end accepted");
  require(parse("",OPENMX_IO_MD_PRESSURE,out)==0 && out.count==2,"absent schedule changed output");
  require(openmx_io_read_md_schedule(nullptr,OPENMX_IO_MD_PRESSURE,&out,nullptr,0)==-1,"null stack");
}
}

int main() {
  try {
    schedules();
    std::remove(path);
  } catch (const std::exception& e) {
    std::remove(path);
    std::cerr<<e.what()<<'\n';
    return 1;
  }
}
