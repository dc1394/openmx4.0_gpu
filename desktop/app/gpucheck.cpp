// SPDX-License-Identifier: GPL-3.0-or-later
#include "gpucheck.hpp"
#include <QCoreApplication>
#include <QDialog>
#include <QDir>
#include <QFileInfo>
#include <QLabel>
#include <QLineEdit>
#include <QPlainTextEdit>
#include <QProcess>
#include <QPushButton>
#include <QRegularExpression>
#include <QTimer>
#include <QTemporaryFile>
#include <QVBoxLayout>
#ifdef Q_OS_WIN
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

int openGpuCheck(const QString &automaticDevices) {
  const QString root=QCoreApplication::applicationDirPath();
  if(!QFileInfo::exists(root+"/runtime/cuda-candidate.json")) return 2;
#ifdef Q_OS_WIN
  // This is a separate verifier process. All workers (including mpiexec,
  // smpd and the test Qt windows) inherit its job from birth. Windows closes
  // the last handle on process exit, also when the user closes the dialog.
  HANDLE job=CreateJobObjectW(nullptr,nullptr);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  if(!job || !SetInformationJobObject(job,JobObjectExtendedLimitInformation,&limits,sizeof(limits)) ||
      !AssignProcessToJobObject(job,GetCurrentProcess())) return 2;
#endif
  QDialog dialog; dialog.resize(750,520); dialog.setWindowTitle(QStringLiteral("OpenMX：CUDAの実機検証"));
  QVBoxLayout layout(&dialog);
  QLabel intro(QStringLiteral("検証するGPU番号を指定してください。複数枚なら 0,1 のように入力します。\n実際にSCF・構造最適化・MDを行い、エネルギーと力が参照値と一致した場合にCUDAを有効にします。"));
  intro.setWordWrap(true); layout.addWidget(&intro);
  QLineEdit devices(automaticDevices.isEmpty()?QStringLiteral("0"):automaticDevices); layout.addWidget(&devices);
  QPushButton start(QStringLiteral("GPUで検証を開始")); layout.addWidget(&start);
  QPlainTextEdit log; log.setReadOnly(true); log.setMaximumBlockCount(1200); layout.addWidget(&log);
  QLabel result; result.setWordWrap(true); layout.addWidget(&result);
  QProcess worker; worker.setProcessChannelMode(QProcess::MergedChannels);
#ifdef Q_OS_WIN
  worker.setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments *a){a->flags|=CREATE_NO_WINDOW;});
#endif
  QDir().mkpath(root+"/runtime/gpu-checks");
  QTemporaryFile transcript(root+"/runtime/gpu-checks/console-XXXXXX.log");
  transcript.setAutoRemove(false);
  if (!transcript.open()) { result.setText(QStringLiteral("展開先に検証ログを書き込めません。")); }
  int status=1;
  auto drain=[&]{ const auto data=worker.readAllStandardOutput(); if(!data.isEmpty()) { if(transcript.isOpen()){transcript.write(data);transcript.flush();} log.appendPlainText(QString::fromUtf8(data).trimmed()); } };
  QObject::connect(&worker,&QProcess::readyReadStandardOutput,&dialog,drain);
  QObject::connect(&worker,qOverload<int,QProcess::ExitStatus>(&QProcess::finished),&dialog,[&](int c,QProcess::ExitStatus e){
    drain(); status=(e==QProcess::NormalExit && c==0)?0:1;
    result.setText(status==0?QStringLiteral("検証に合格しました。このウィンドウを閉じ、計算画面でCUDAを選んでください。"):
      QStringLiteral("検証に合格しませんでした。CPU設定と、以前に合格したGPU設定は保持しています。ログを確認してください。"));
    start.setEnabled(true); devices.setEnabled(true); if(!automaticDevices.isEmpty()) dialog.done(status);
  });
  QObject::connect(&worker,&QProcess::errorOccurred,&dialog,[&](QProcess::ProcessError e){
    if(e==QProcess::FailedToStart) {result.setText(worker.errorString());start.setEnabled(true);devices.setEnabled(true);
      if(!automaticDevices.isEmpty()) dialog.done(2);}
  });
  auto run=[&]{
    const auto ids=devices.text().trimmed();
    if(!QRegularExpression(QStringLiteral("^[0-9]+(,[0-9]+)*$")).match(ids).hasMatch()) {
      result.setText(QStringLiteral("GPU番号を 0 または 0,1 の形式で入力してください。"));
      if(!automaticDevices.isEmpty()) dialog.done(2); return;
    }
    log.clear();start.setEnabled(false);devices.setEnabled(false);status=1;
    result.setText(QStringLiteral("検証中です。中断するにはこのウィンドウを閉じてください。"));
    worker.setWorkingDirectory(root);
    worker.start(root+"/validation/python/python.exe",{"-X","utf8","-u",root+"/validation/qualify_local.py","--devices",ids});
  };
  QObject::connect(&start,&QPushButton::clicked,&dialog,run);
  if(!automaticDevices.isEmpty()) QTimer::singleShot(0,&dialog,run);
  dialog.exec();
  if(worker.state()!=QProcess::NotRunning){worker.kill();worker.waitForFinished(3000);return 1;}
  return status;
}
