// SPDX-License-Identifier: GPL-3.0-or-later
#include "mainwindow.hpp"
#include "gpucheck.hpp"
#include <QApplication>
#include <QSettings>
#include <QStyleFactory>
#include <iostream>

int main(int argc, char **argv) {
  QApplication app(argc, argv);
  app.setApplicationName("OpenMX Desktop");
  app.setOrganizationName("OpenMX");
  app.setApplicationVersion("0.1.0-dev");
  app.setStyle(QStyleFactory::create("Fusion"));
  if (app.arguments().value(1)=="--check-cuda")
    return openGpuCheck(app.arguments().value(2));
  if (app.arguments().value(1) == "--verify-calculation") {
    const auto settings = qEnvironmentVariable("OPENMX_VERIFY_SETTINGS");
    if (!settings.isEmpty()) {
      QSettings::setDefaultFormat(QSettings::IniFormat);
      QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, settings);
    } else app.setApplicationName("OpenMX Desktop Validation");
  }
  MainWindow window;
  if (app.arguments().value(1) == "--convert-cif") {
    const auto args = app.arguments();
    if (args.size() < 4) return 1;
    for (const auto &flag : args.mid(4))
      if (flag != "--primitive" && flag != "--cartesian") return 1;
    return window.newCifInput(args[2], args[3], args.contains("--primitive"), !args.contains("--cartesian")) ? 0 : 1;
  }
  if (app.arguments().contains("--smoke-test"))
    return window.smokeTest() ? 0 : 1;
  if ((app.arguments().size() == 5 || app.arguments().size() == 6) && app.arguments()[1] == "--verify-calculation")
    return window.verifyCalculation(app.arguments()[2], app.arguments()[3], app.arguments()[4].toInt(), app.arguments().value(5)) ? 0 : 1;
  if (app.arguments().size() > 1)
    window.openInput(app.arguments()[1]);
  window.show();
  return app.exec();
}
