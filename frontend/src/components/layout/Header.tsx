import { Activity } from 'lucide-react';

export function Header() {
  return (
    <header className="bg-white border-b border-neutral-200 sticky top-0 z-50">
      <div className="px-6 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 bg-primary-50 rounded-lg">
              <Activity className="h-6 w-6 text-primary-600" />
            </div>
            <div>
              <h1 className="text-xl font-semibold text-neutral-900">
                Sri Lankan Stock Market Prediction
              </h1>
              <p className="text-sm text-neutral-500">
                Machine Learning Research Platform
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <div className="px-3 py-1.5 bg-green-50 border border-green-200 rounded-md">
              <span className="flex items-center gap-2 text-sm text-green-700">
                <span className="h-2 w-2 bg-green-500 rounded-full animate-pulse" />
                System Active
              </span>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}