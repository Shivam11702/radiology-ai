import { NavLink, Outlet } from 'react-router-dom'
import MeshBackground from './MeshBackground'
import ChatAssistant from './ChatAssistant'
import { useStudyChat } from '../context/StudyChatContext'

export default function Layout({ user, onLogout }) {
  const { studyContext } = useStudyChat()

  const navClass = ({ isActive }) =>
    `px-4 py-1.5 rounded-full text-sm tracking-tight transition-colors ${
      isActive
        ? 'text-sk-ink font-semibold bg-sk-tertiary'
        : 'text-sk-muted hover:text-sk-ink hover:bg-sk-secondary'
    }`

  return (
    <div className="min-h-screen relative font-sans bg-sk-primary text-sk-ink">
      <MeshBackground />

      <header className="glass-nav sticky top-0 z-50">
        <div className="max-w-[1680px] mx-auto px-4 md:px-10 lg:px-[90px]">
          <div className="flex items-center justify-between h-16 gap-6">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-sk-ink flex items-center justify-center">
                <svg className="w-4 h-4 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.75}
                    d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2z" />
                </svg>
              </div>
              <span className="text-base font-semibold tracking-tight text-sk-ink">Radiology</span>
            </div>

            <nav className="hidden md:flex items-center gap-2">
              <NavLink to="/" className={navClass} end>Dashboard</NavLink>
              <NavLink to="/analyze" className={navClass}>Analyze</NavLink>
              <NavLink to="/patients" className={navClass}>Patients</NavLink>
              <NavLink to="/history" className={navClass}>History</NavLink>
              {(user.role === 'admin' || user.role === 'radiologist') && (
                <NavLink to="/audit" className={navClass}>Audit</NavLink>
              )}
            </nav>

            <div className="flex items-center gap-4">
              <div className="text-right hidden sm:flex items-center gap-2">
                <span className="text-sm font-medium text-sk-ink">{user.full_name}</span>
                <span className="text-xs text-sk-muted capitalize">({user.role})</span>
              </div>
              <button
                onClick={onLogout}
                className="text-sm font-normal text-sk-link hover:underline px-2 py-1"
              >
                Sign out
              </button>
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-[1680px] mx-auto px-4 md:px-10 lg:px-[90px] py-8">
        <Outlet />
      </main>

      <ChatAssistant studyContext={studyContext} />
    </div>
  )
}
