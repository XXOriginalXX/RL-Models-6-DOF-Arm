import { useEffect, useState } from 'react';
import { AlertCircle, Cpu, Zap, Thermometer, Activity, Navigation, Gauge, Shield, ChevronRight } from 'lucide-react';

const API_BASE = 'http://localhost:8000';

interface BatteryData {
  soc: number;
  voltage: number;
  current: number;
  temp: number;
  active: boolean;
}

interface MotorData {
  rpm: number;
  torque: number;
  temp: number;
  current: number;
  efficiency: number;
}

interface RuleDetail {
  name: string;
  description: string;
  action: string;
  severity: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
}

interface SystemData {
  battery1: BatteryData;
  battery2: BatteryData;
  motor1: MotorData;
  motor2: MotorData;
  controller: {
    mosfetTemp: number;
    inputCurrent: number;
    outputVoltage: number;
  };
  accelerometer: {
    accelX: number;
    accelY: number;
    accelZ: number;
    gyroX: number;
    gyroY: number;
    gyroZ: number;
    magX: number;
    magY: number;
    magZ: number;
  };
  position: {
    latitude: number;
    longitude: number;
    altitude: number;
  };
  roadConditions: {
    gradient: number;
    quality: string;
    surface: string;
  };
  aiControl: {
    power: number;
    torque: number;
    thermal: number;
    voltage: number;
    confidence: number;
  };
  usControl: {
    power: number;
    torque: number;
    thermal: number;
    voltage: number;
  };
  speed: number;
  interventions: RuleDetail[];
  rlBaseline: {
    power: number;
    torque: number;
    thermal: number;
    voltage: number;
  };
}

function App() {
  const [systemData, setSystemData] = useState<SystemData>({
    battery1: { soc: 0, voltage: 0, current: 0, temp: 0, active: true },
    battery2: { soc: 0, voltage: 0, current: 0, temp: 0, active: false },
    motor1: { rpm: 0, torque: 0, temp: 0, current: 0, efficiency: 0 },
    motor2: { rpm: 0, torque: 0, temp: 0, current: 0, efficiency: 0 },
    controller: { mosfetTemp: 0, inputCurrent: 0, outputVoltage: 0 },
    accelerometer: { accelX: 0, accelY: 0, accelZ: 0, gyroX: 0, gyroY: 0, gyroZ: 0, magX: 0, magY: 0, magZ: 0 },
    position: { latitude: 0, longitude: 0, altitude: 0 },
    roadConditions: { gradient: 0, quality: 'Good', surface: 'Asphalt' },
    aiControl: { power: 0, torque: 0, thermal: 0, voltage: 0, confidence: 0 },
    usControl: { power: 0, torque: 0, thermal: 0, voltage: 0 },
    speed: 0,
    interventions: [],
    rlBaseline: { power: 0, torque: 0, thermal: 0, voltage: 0 },
  });

  const [alerts, setAlerts] = useState<string[]>([]);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const batteryRes = await fetch(`${API_BASE}/api/battery/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
        });
        const batteryData = await batteryRes.json();

        const motorInputs = [
          {
            speed_rpm: 2500 + Math.random() * 500,
            torque_nm: 150 + Math.random() * 50,
            current_a: 200 + Math.random() * 50,
            voltage_v: 380 + Math.random() * 20,
            power_w: 50000 + Math.random() * 10000,
            flux_wb: 0.8 + Math.random() * 0.1,
            control_error_rpm: Math.random() * 10,
            torque_ripple_nm: Math.random() * 5,
          },
        ];

        const motorRes = await fetch(`${API_BASE}/api/motor/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(motorInputs),
        });
        const motorData = await motorRes.json();

        const dcdcInputs = [
          {
            vin: 400 + Math.random() * 20,
            resistance: 0.1,
            inductance: 0.001,
            capacitance: 0.0001,
            diode_vf: 0.7,
          },
        ];

        const dcdcRes = await fetch(`${API_BASE}/api/dcdc/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(dcdcInputs),
        });
        const dcdcData = await dcdcRes.json();

        const soc = batteryData.predictions[0]?.soc_percentage || 0;
        const motorSuccess = motorData.predictions[0]?.success_probability || 0;
        const vout = dcdcData.predictions[0]?.vout_voltage || 0;

        const metaRes = await fetch(`${API_BASE}/api/meta/control`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            soc_values: [soc / 100],
            motor_success: [motorSuccess],
            vout_values: [vout],
          }),
        });
        const metaData = await metaRes.json();

        const vehicleState = {
          battery1_soc: soc,
          battery1_voltage: 380 + Math.random() * 20,
          battery1_current: 150 + Math.random() * 30,
          battery1_temp: 35 + Math.random() * 40,
          battery2_soc: 85 + Math.random() * 10,
          battery2_voltage: 390 + Math.random() * 10,
          battery2_current: 50 + Math.random() * 20,
          battery2_temp: 30 + Math.random() * 15,
          motor1_rpm: motorInputs[0].speed_rpm,
          motor1_torque: motorInputs[0].torque_nm,
          motor1_temp: 70 + Math.random() * 35,
          motor1_current: motorInputs[0].current_a,
          motor2_rpm: 2300 + Math.random() * 400,
          motor2_torque: 140 + Math.random() * 40,
          motor2_temp: 65 + Math.random() * 30,
          motor2_current: 180 + Math.random() * 40,
          vehicle_speed: 75 + Math.random() * 25,
          road_gradient: Math.random() * 10 - 2,
        };

        const rlRes = await fetch(`${API_BASE}/api/rl/action`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(vehicleState),
        });
        const rlData = await rlRes.json();

        const newAlerts: string[] = [];
        const battery1Active = vehicleState.battery1_temp < 70;
        const battery2Active = !battery1Active;

        if (vehicleState.battery1_temp > 70) {
          newAlerts.push('Battery 1 Overheating - Switched to Battery 2');
        }
        if (vehicleState.battery2_temp > 70) {
          newAlerts.push('Battery 2 Overheating');
        }
        if (vehicleState.motor1_temp > 100) {
          newAlerts.push('Motor 1 Over Temperature Limit');
        }
        if (vehicleState.motor2_temp > 100) {
          newAlerts.push('Motor 2 Over Temperature Limit');
        }
        if (soc < 20) {
          newAlerts.push('Battery SOC Critical');
        }

        setAlerts(newAlerts.concat(rlData.rules_applied || []));

        setSystemData({
          battery1: {
            soc,
            voltage: vehicleState.battery1_voltage,
            current: vehicleState.battery1_current,
            temp: vehicleState.battery1_temp,
            active: battery1Active,
          },
          battery2: {
            soc: vehicleState.battery2_soc,
            voltage: vehicleState.battery2_voltage,
            current: vehicleState.battery2_current,
            temp: vehicleState.battery2_temp,
            active: battery2Active,
          },
          motor1: {
            rpm: vehicleState.motor1_rpm,
            torque: vehicleState.motor1_torque,
            temp: vehicleState.motor1_temp,
            current: vehicleState.motor1_current,
            efficiency: motorSuccess * 100,
          },
          motor2: {
            rpm: vehicleState.motor2_rpm,
            torque: vehicleState.motor2_torque,
            temp: vehicleState.motor2_temp,
            current: vehicleState.motor2_current,
            efficiency: 95 + Math.random() * 3,
          },
          controller: {
            mosfetTemp: 55 + Math.random() * 25,
            inputCurrent: vehicleState.battery1_current + vehicleState.battery2_current,
            outputVoltage: vout,
          },
          accelerometer: {
            accelX: Math.random() * 2 - 1,
            accelY: Math.random() * 2 - 1,
            accelZ: 9.8 + Math.random() * 0.5,
            gyroX: Math.random() * 0.5 - 0.25,
            gyroY: Math.random() * 0.5 - 0.25,
            gyroZ: Math.random() * 0.5 - 0.25,
            magX: 25 + Math.random() * 10,
            magY: -15 + Math.random() * 10,
            magZ: 40 + Math.random() * 10,
          },
          position: {
            latitude: 37.7749 + Math.random() * 0.01,
            longitude: -122.4194 + Math.random() * 0.01,
            altitude: 15 + Math.random() * 5,
          },
          roadConditions: {
            gradient: vehicleState.road_gradient,
            quality: Math.random() > 0.7 ? 'Fair' : 'Good',
            surface: 'Asphalt',
          },
          aiControl: {
            power: rlData.final_action.power * 100,
            torque: rlData.final_action.torque * 100,
            thermal: rlData.final_action.thermal * 100,
            voltage: rlData.final_action.voltage * 100,
            confidence: rlData.ai_confidence * 100,
          },
          usControl: {
            power: metaData.control_outputs[0]?.power_allocation_percentage || 0,
            torque: metaData.control_outputs[0]?.torque_limit_percentage || 0,
            thermal: metaData.control_outputs[0]?.thermal_management_percentage || 0,
            voltage: metaData.control_outputs[0]?.voltage_control_percentage || 0,
          },
          speed: vehicleState.vehicle_speed,
          interventions: rlData.rule_details || [],
          rlBaseline: {
            power: rlData.rl_action.power * 100,
            torque: rlData.rl_action.torque * 100,
            thermal: rlData.rl_action.thermal * 100,
            voltage: rlData.rl_action.voltage * 100,
          },
        });
      } catch (error) {
        console.error('Error fetching data:', error);
      }
    };

    fetchData();
    const interval = setInterval(fetchData, 2000);
    return () => clearInterval(interval);
  }, []);

  const StatusIndicator = ({ active, alert }: { active: boolean; alert: boolean }) => (
    <div className={`w-3 h-3 rounded-full ${alert ? 'bg-red-500 animate-pulse' : active ? 'bg-green-500' : 'bg-gray-500'}`} />
  );

  const MetricBox = ({
    title,
    value,
    unit,
    icon: Icon,
    alert,
    subtitle
  }: {
    title: string;
    value: number | string;
    unit?: string;
    icon: any;
    alert?: boolean;
    subtitle?: string;
  }) => (
    <div className={`bg-gray-800 rounded-lg p-4 border-2 ${alert ? 'border-red-500' : 'border-gray-700'}`}>
      <div className="flex items-center justify-between mb-2">
        <div className="flex items-center gap-2">
          <Icon className="w-5 h-5 text-cyan-400" />
          <h3 className="text-sm font-semibold text-gray-300">{title}</h3>
        </div>
        <StatusIndicator active={!alert} alert={alert || false} />
      </div>
      <div className="text-2xl font-bold text-white">
        {typeof value === 'number' ? value.toFixed(2) : value}
        {unit && <span className="text-lg text-gray-400 ml-1">{unit}</span>}
      </div>
      {subtitle && <div className="text-xs text-gray-500 mt-1">{subtitle}</div>}
    </div>
  );

  return (
    <div className="min-h-screen bg-gray-900 text-white p-6">
      <div className="max-w-[1800px] mx-auto">
        <div className="mb-6">
          <h1 className="text-4xl font-bold text-cyan-400 mb-2">HAEIS EV Control System</h1>
          <p className="text-gray-400">Real-Time AI-Powered Battery & Motor Management</p>
        </div>

        {alerts.length > 0 && (
          <div className="bg-red-900 border-2 border-red-500 rounded-lg p-4 mb-6">
            <div className="flex items-center gap-2 mb-2">
              <AlertCircle className="w-5 h-5" />
              <h3 className="font-bold">System Alerts</h3>
            </div>
            <ul className="space-y-1">
              {alerts.map((alert, i) => (
                <li key={i} className="text-sm">{alert}</li>
              ))}
            </ul>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
          <div className="bg-gray-800 rounded-lg p-6 border-2 border-cyan-600">
            <h2 className="text-2xl font-bold text-cyan-400 mb-4 flex items-center gap-2">
              <Cpu className="w-6 h-6" />
              US (User System) Control
            </h2>
            <div className="grid grid-cols-2 gap-4">
              <MetricBox title="Power Allocation" value={systemData.usControl.power} unit="%" icon={Zap} />
              <MetricBox title="Torque Limit" value={systemData.usControl.torque} unit="%" icon={Gauge} />
              <MetricBox title="Thermal Management" value={systemData.usControl.thermal} unit="%" icon={Thermometer} />
              <MetricBox title="Voltage Control" value={systemData.usControl.voltage} unit="%" icon={Activity} />
            </div>
          </div>

          <div className="bg-gray-800 rounded-lg p-6 border-2 border-green-600">
            <h2 className="text-2xl font-bold text-green-400 mb-4 flex items-center gap-2">
              <Cpu className="w-6 h-6" />
              AI Control (RL Model)
            </h2>
            <div className="grid grid-cols-2 gap-4">
              <MetricBox title="Power Allocation" value={systemData.aiControl.power} unit="%" icon={Zap} />
              <MetricBox title="Torque Limit" value={systemData.aiControl.torque} unit="%" icon={Gauge} />
              <MetricBox title="Thermal Management" value={systemData.aiControl.thermal} unit="%" icon={Thermometer} />
              <MetricBox title="Voltage Control" value={systemData.aiControl.voltage} unit="%" icon={Activity} />
            </div>
            <div className="mt-4 bg-gray-900 rounded p-3">
              <div className="text-sm text-gray-400">AI Confidence</div>
              <div className="text-xl font-bold text-green-400">{systemData.aiControl.confidence.toFixed(1)}%</div>
            </div>
          </div>
        </div>

        {systemData.interventions.length > 0 && (
          <div className="bg-gray-800 rounded-lg p-6 border-2 border-yellow-600 mb-6">
            <h2 className="text-2xl font-bold text-yellow-400 mb-4 flex items-center gap-2">
              <Shield className="w-6 h-6" />
              AI Interventions Active
            </h2>
            <div className="space-y-3">
              {systemData.interventions.map((rule, idx) => {
                const severityColors: Record<string, string> = {
                  LOW: 'border-blue-500 bg-blue-900/30',
                  MEDIUM: 'border-yellow-500 bg-yellow-900/30',
                  HIGH: 'border-orange-500 bg-orange-900/30',
                  CRITICAL: 'border-red-500 bg-red-900/30',
                };
                const severityBadge: Record<string, string> = {
                  LOW: 'bg-blue-600 text-blue-100',
                  MEDIUM: 'bg-yellow-600 text-yellow-100',
                  HIGH: 'bg-orange-600 text-orange-100',
                  CRITICAL: 'bg-red-600 text-red-100',
                };
                const severityIcon: Record<string, string> = {
                  LOW: 'text-blue-400',
                  MEDIUM: 'text-yellow-400',
                  HIGH: 'text-orange-400',
                  CRITICAL: 'text-red-400',
                };

                return (
                  <div key={idx} className={`rounded-lg p-4 border-2 ${severityColors[rule.severity]}`}>
                    <div className="flex items-start justify-between mb-2">
                      <div className="flex-1">
                        <div className="flex items-center gap-2 mb-1">
                          <h3 className="font-bold text-lg">{rule.name}</h3>
                          <span className={`text-xs font-bold px-2 py-1 rounded ${severityBadge[rule.severity]}`}>
                            {rule.severity}
                          </span>
                        </div>
                        <p className="text-sm text-gray-300 mb-2">{rule.description}</p>
                        <div className="flex items-center gap-2 text-sm">
                          <ChevronRight className={`w-4 h-4 ${severityIcon[rule.severity]}`} />
                          <span className="text-gray-200 font-semibold">{rule.action}</span>
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        <div className="bg-gray-800 rounded-lg p-6 border-2 border-purple-600 mb-6">
          <h2 className="text-2xl font-bold text-purple-400 mb-4">RL Baseline vs Final Action</h2>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="bg-gray-900 rounded p-4">
              <div className="text-xs text-gray-400 mb-3 font-semibold">POWER</div>
              <div className="space-y-2">
                <div>
                  <div className="text-xs text-gray-500 mb-1">RL Baseline</div>
                  <div className="text-xl font-bold text-blue-400">{systemData.rlBaseline.power.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-blue-500 rounded-full" style={{ width: `${systemData.rlBaseline.power}%` }} />
                </div>
                <div>
                  <div className="text-xs text-gray-500 mb-1">Final (Adjusted)</div>
                  <div className="text-xl font-bold text-green-400">{systemData.aiControl.power.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-green-500 rounded-full" style={{ width: `${systemData.aiControl.power}%` }} />
                </div>
              </div>
            </div>

            <div className="bg-gray-900 rounded p-4">
              <div className="text-xs text-gray-400 mb-3 font-semibold">TORQUE</div>
              <div className="space-y-2">
                <div>
                  <div className="text-xs text-gray-500 mb-1">RL Baseline</div>
                  <div className="text-xl font-bold text-blue-400">{systemData.rlBaseline.torque.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-blue-500 rounded-full" style={{ width: `${systemData.rlBaseline.torque}%` }} />
                </div>
                <div>
                  <div className="text-xs text-gray-500 mb-1">Final (Adjusted)</div>
                  <div className="text-xl font-bold text-green-400">{systemData.aiControl.torque.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-green-500 rounded-full" style={{ width: `${systemData.aiControl.torque}%` }} />
                </div>
              </div>
            </div>

            <div className="bg-gray-900 rounded p-4">
              <div className="text-xs text-gray-400 mb-3 font-semibold">THERMAL</div>
              <div className="space-y-2">
                <div>
                  <div className="text-xs text-gray-500 mb-1">RL Baseline</div>
                  <div className="text-xl font-bold text-blue-400">{systemData.rlBaseline.thermal.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-blue-500 rounded-full" style={{ width: `${systemData.rlBaseline.thermal}%` }} />
                </div>
                <div>
                  <div className="text-xs text-gray-500 mb-1">Final (Adjusted)</div>
                  <div className="text-xl font-bold text-green-400">{systemData.aiControl.thermal.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-green-500 rounded-full" style={{ width: `${systemData.aiControl.thermal}%` }} />
                </div>
              </div>
            </div>

            <div className="bg-gray-900 rounded p-4">
              <div className="text-xs text-gray-400 mb-3 font-semibold">VOLTAGE</div>
              <div className="space-y-2">
                <div>
                  <div className="text-xs text-gray-500 mb-1">RL Baseline</div>
                  <div className="text-xl font-bold text-blue-400">{systemData.rlBaseline.voltage.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-blue-500 rounded-full" style={{ width: `${systemData.rlBaseline.voltage}%` }} />
                </div>
                <div>
                  <div className="text-xs text-gray-500 mb-1">Final (Adjusted)</div>
                  <div className="text-xl font-bold text-green-400">{systemData.aiControl.voltage.toFixed(1)}%</div>
                </div>
                <div className="h-1 bg-gray-700 rounded-full">
                  <div className="h-full bg-green-500 rounded-full" style={{ width: `${systemData.aiControl.voltage}%` }} />
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
          <div className={`bg-gray-800 rounded-lg p-6 border-2 ${systemData.battery1.active ? 'border-green-500' : 'border-gray-700'}`}>
            <h2 className="text-xl font-bold mb-4 flex items-center justify-between">
              <span>Battery Pack 1</span>
              {systemData.battery1.active && <span className="text-green-400 text-sm">ACTIVE</span>}
            </h2>
            <div className="grid grid-cols-2 gap-4">
              <MetricBox
                title="State of Charge"
                value={systemData.battery1.soc}
                unit="%"
                icon={Zap}
                alert={systemData.battery1.soc < 20}
              />
              <MetricBox
                title="Voltage"
                value={systemData.battery1.voltage}
                unit="V"
                icon={Activity}
              />
              <MetricBox
                title="Current"
                value={systemData.battery1.current}
                unit="A"
                icon={Zap}
              />
              <MetricBox
                title="Temperature"
                value={systemData.battery1.temp}
                unit="°C"
                icon={Thermometer}
                alert={systemData.battery1.temp > 70}
              />
            </div>
          </div>

          <div className={`bg-gray-800 rounded-lg p-6 border-2 ${systemData.battery2.active ? 'border-green-500' : 'border-gray-700'}`}>
            <h2 className="text-xl font-bold mb-4 flex items-center justify-between">
              <span>Battery Pack 2</span>
              {systemData.battery2.active && <span className="text-green-400 text-sm">ACTIVE</span>}
            </h2>
            <div className="grid grid-cols-2 gap-4">
              <MetricBox
                title="State of Charge"
                value={systemData.battery2.soc}
                unit="%"
                icon={Zap}
                alert={systemData.battery2.soc < 20}
              />
              <MetricBox
                title="Voltage"
                value={systemData.battery2.voltage}
                unit="V"
                icon={Activity}
              />
              <MetricBox
                title="Current"
                value={systemData.battery2.current}
                unit="A"
                icon={Zap}
              />
              <MetricBox
                title="Temperature"
                value={systemData.battery2.temp}
                unit="°C"
                icon={Thermometer}
                alert={systemData.battery2.temp > 70}
              />
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
          <div className="bg-gray-800 rounded-lg p-6 border-2 border-gray-700">
            <h2 className="text-xl font-bold mb-4">Motor 1</h2>
            <div className="grid grid-cols-2 gap-4">
              <MetricBox title="RPM" value={systemData.motor1.rpm} unit="RPM" icon={Gauge} />
              <MetricBox title="Torque" value={systemData.motor1.torque} unit="Nm" icon={Activity} />
              <MetricBox title="Current" value={systemData.motor1.current} unit="A" icon={Zap} />
              <MetricBox
                title="Temperature"
                value={systemData.motor1.temp}
                unit="°C"
                icon={Thermometer}
                alert={systemData.motor1.temp > 100}
              />
              <div className="col-span-2">
                <MetricBox
                  title="Efficiency (AI Predicted)"
                  value={systemData.motor1.efficiency}
                  unit="%"
                  icon={Activity}
                  subtitle="LSTM/TCN Model"
                />
              </div>
            </div>
          </div>

          <div className="bg-gray-800 rounded-lg p-6 border-2 border-gray-700">
            <h2 className="text-xl font-bold mb-4">Motor 2</h2>
            <div className="grid grid-cols-2 gap-4">
              <MetricBox title="RPM" value={systemData.motor2.rpm} unit="RPM" icon={Gauge} />
              <MetricBox title="Torque" value={systemData.motor2.torque} unit="Nm" icon={Activity} />
              <MetricBox title="Current" value={systemData.motor2.current} unit="A" icon={Zap} />
              <MetricBox
                title="Temperature"
                value={systemData.motor2.temp}
                unit="°C"
                icon={Thermometer}
                alert={systemData.motor2.temp > 100}
              />
              <div className="col-span-2">
                <MetricBox title="Efficiency" value={systemData.motor2.efficiency} unit="%" icon={Activity} />
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-6">
          <div className="bg-gray-800 rounded-lg p-6 border-2 border-gray-700">
            <h2 className="text-xl font-bold mb-4">Controller & MOSFET</h2>
            <div className="space-y-4">
              <MetricBox
                title="MOSFET Temperature"
                value={systemData.controller.mosfetTemp}
                unit="°C"
                icon={Thermometer}
                alert={systemData.controller.mosfetTemp > 80}
              />
              <MetricBox
                title="Input Current"
                value={systemData.controller.inputCurrent}
                unit="A"
                icon={Zap}
              />
              <MetricBox
                title="Output Voltage"
                value={systemData.controller.outputVoltage}
                unit="V"
                icon={Activity}
                subtitle="DC-DC LSTM Model"
              />
            </div>
          </div>

          <div className="bg-gray-800 rounded-lg p-6 border-2 border-gray-700">
            <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
              <Navigation className="w-5 h-5" />
              9-Axis IMU Data
            </h2>
            <div className="space-y-3">
              <div>
                <div className="text-xs text-gray-400 mb-1">Accelerometer (m/s²)</div>
                <div className="grid grid-cols-3 gap-2 text-sm">
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">X</div>
                    <div className="font-bold">{systemData.accelerometer.accelX.toFixed(2)}</div>
                  </div>
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">Y</div>
                    <div className="font-bold">{systemData.accelerometer.accelY.toFixed(2)}</div>
                  </div>
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">Z</div>
                    <div className="font-bold">{systemData.accelerometer.accelZ.toFixed(2)}</div>
                  </div>
                </div>
              </div>
              <div>
                <div className="text-xs text-gray-400 mb-1">Gyroscope (rad/s)</div>
                <div className="grid grid-cols-3 gap-2 text-sm">
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">X</div>
                    <div className="font-bold">{systemData.accelerometer.gyroX.toFixed(2)}</div>
                  </div>
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">Y</div>
                    <div className="font-bold">{systemData.accelerometer.gyroY.toFixed(2)}</div>
                  </div>
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">Z</div>
                    <div className="font-bold">{systemData.accelerometer.gyroZ.toFixed(2)}</div>
                  </div>
                </div>
              </div>
              <div>
                <div className="text-xs text-gray-400 mb-1">Magnetometer (µT)</div>
                <div className="grid grid-cols-3 gap-2 text-sm">
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">X</div>
                    <div className="font-bold">{systemData.accelerometer.magX.toFixed(1)}</div>
                  </div>
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">Y</div>
                    <div className="font-bold">{systemData.accelerometer.magY.toFixed(1)}</div>
                  </div>
                  <div className="bg-gray-900 p-2 rounded">
                    <div className="text-gray-400">Z</div>
                    <div className="font-bold">{systemData.accelerometer.magZ.toFixed(1)}</div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="bg-gray-800 rounded-lg p-6 border-2 border-gray-700">
            <h2 className="text-xl font-bold mb-4">Position & Road</h2>
            <div className="space-y-4">
              <div className="bg-gray-900 rounded p-3">
                <div className="text-xs text-gray-400 mb-2">GPS Position</div>
                <div className="text-sm space-y-1">
                  <div className="flex justify-between">
                    <span className="text-gray-400">Lat:</span>
                    <span className="font-mono">{systemData.position.latitude.toFixed(6)}°</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-400">Lon:</span>
                    <span className="font-mono">{systemData.position.longitude.toFixed(6)}°</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-400">Alt:</span>
                    <span className="font-mono">{systemData.position.altitude.toFixed(1)} m</span>
                  </div>
                </div>
              </div>
              <div className="bg-gray-900 rounded p-3">
                <div className="text-xs text-gray-400 mb-2">Road Conditions</div>
                <div className="text-sm space-y-1">
                  <div className="flex justify-between">
                    <span className="text-gray-400">Gradient:</span>
                    <span className="font-bold">{systemData.roadConditions.gradient.toFixed(2)}°</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-400">Quality:</span>
                    <span className="font-bold">{systemData.roadConditions.quality}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-400">Surface:</span>
                    <span className="font-bold">{systemData.roadConditions.surface}</span>
                  </div>
                </div>
              </div>
              <MetricBox
                title="Vehicle Speed"
                value={systemData.speed}
                unit="km/h"
                icon={Gauge}
              />
            </div>
          </div>
        </div>

        <div className="bg-gray-800 rounded-lg p-4 border-2 border-gray-700">
          <div className="flex items-center justify-between text-sm text-gray-400">
            <div>HAEIS © 2024 | AI-Powered EV Management System</div>
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse" />
                <span>System Active</span>
              </div>
              <div>Models: LSTM | TCN | RL | Meta-Controller</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
