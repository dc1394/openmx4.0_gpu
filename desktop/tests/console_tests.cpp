// SPDX-License-Identifier: GPL-3.0-or-later
#include "runner.hpp"
#include <QApplication>
#include <QDir>
#include <QPlainTextEdit>
#include <cstdio>
#include <stdexcept>

namespace {
void check(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
}

struct RunnerConsoleTest {
  static void replay(int deviceCount) {
    Runner runner;
    runner.work_ = std::make_unique<QTemporaryDir>();
    check(runner.work_->isValid(), "create run directory");
    runner.directory_ = runner.work_->path();
    runner.cudaRun_ = true;
    runner.cudaDeviceCount_ = deviceCount;
    runner.log_.setFileName(runner.work_->filePath("console.log"));
    check(runner.log_.open(QIODevice::WriteOnly), "open transcript");
    QPlainTextEdit console;
    runner.output = [&](const QString &text){ console.insertPlainText(text); };
    QByteArray host, worker, expected;
    for (const auto *matrix : {"overlap", "nonlocal", "VNA projector"}) {
      const QByteArray row = QByteArray("<MD= 1>  Calculation of the ") + matrix + " matrix (GPU-accelerated)\n";
      const auto split = row.size()/2;
      runner.appendOutputLines(host, row.first(split), false);
      runner.flushPreview();
      check(console.toPlainText().toUtf8() == expected, "premature partial line");
      runner.appendOutputLines(host, row.sliced(split), false);
      runner.flushPreview();
      expected += row;
    }
    const QByteArray error = "OpenMX native CUDA: requested devices unavailable";
    runner.appendOutputLines(worker, error, true);
    runner.flushPreview();
    expected += error + '\n';
    QFile saved(runner.log_.fileName());
    check(saved.open(QIODevice::ReadOnly), "read transcript");
    check(saved.readAll() == expected && console.toPlainText().toUtf8() == expected, "unexpected console output");
    check(runner.cudaError_ == QString::fromLatin1(error), "missing driver error");
    const QDir receipts(runner.work_->filePath(".openmx-console"));
    check(receipts.mkpath("."), "create private receipt directory");
    auto receipt = [&](int count){
      QFile file(receipts.filePath(QStringLiteral("cuda-solve-%1.ok").arg(count)));
      check(file.open(QIODevice::WriteOnly | QIODevice::NewOnly), "write receipt");
    };
    receipt(deviceCount + 1);
    runner.assess(1, false);
    check(!runner.deviceSolve_, "text or wrong device count accepted as a solve");
    receipt(deviceCount);
    runner.assess(1, false);
    check(runner.deviceSolve_, "completed solve not recognized");
  }
};
int main(int argc, char **argv) {
  QApplication app(argc, argv);
  try {
    RunnerConsoleTest::replay(1);
    RunnerConsoleTest::replay(2);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
