import { useState, useEffect } from 'react'
import { Header } from '@/shared/components/Header'
import { IS_LOCAL_APP } from '@/shared/config/env'
import { useBackendHealth } from '@/shared/hooks/useBackendHealth'
import { Button } from '@/shared/ui/button'
import type { UserProfile } from '@/shared/types/user'
import { AdminPage } from '@/features/admin/AdminPage'
import { LoginPage } from '@/features/auth/LoginPage'
import { useAuth } from '@/features/auth/hooks/useAuth'
import { CreditBanner } from '@/features/credit/CreditBanner'
import { useCredit } from '@/features/credit/useCredit'
import { ConversationSidebar } from '@/features/conversations/ConversationSidebar'
import { useConversations } from '@/features/conversations/hooks/useConversations'
import { ChatWindow } from '@/features/chat/ChatWindow'
import { ChatInput } from '@/features/chat/ChatInput'
import { useChat } from '@/features/chat/hooks/useChat'
import { useDocuments } from '@/features/documents/hooks/useDocuments'
import { FilingViewerPanel } from '@/features/filing-viewer/FilingViewerPanel'
import { useFilingViewer } from '@/features/filing-viewer/hooks/useFilingViewer'

export function App() {
  const { auth, check, logInAs, logOut } = useAuth()

  if (auth.status === 'logged-in') {
    // Keyed by user: nothing of the last user's chats stays on screen for the next one
    return <Workspace key={auth.user.id} user={auth.user} onLogOut={logOut} />
  }
  if (auth.status === 'logged-out') {
    return <LoginPage expired={auth.expired} isNew={auth.isNew} onLoggedIn={logInAs} />
  }
  return (
    <main className="min-h-screen bg-canvas text-dim font-mono text-sm flex flex-col items-center justify-center gap-4">
      {auth.status === 'checking' ? (
        'CONNECTING'
      ) : (
        <>
          <p role="alert">The backend cannot be reached.</p>
          <Button variant="outline" size="sm" onClick={check}>
            Try again
          </Button>
        </>
      )}
    </main>
  )
}

interface WorkspaceProps {
  user: UserProfile
  onLogOut: () => void
}

function Workspace({ user, onLogOut }: WorkspaceProps) {
  const [isSidebarOpen, setIsSidebarOpen] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 768 : true
  )

  // 1. Backend status & documents
  const { status: backendStatus } = useBackendHealth()
  const { documents, refreshDocuments } = useDocuments()

  // 2. Conversation management and URL state
  const {
    conversations,
    activeConversationId,
    setActiveConversationId,
    loadConversations,
    deleteConversationItem,
  } = useConversations()

  // 3. Active chat session, message sending, and loading states
  const { messages, activeMilestones, isLoading, sendMessage } = useChat({
    activeConversationId,
    onConversationUpdated: async (convId) => {
      await loadConversations(convId)
    },
  })
  const filingViewer = useFilingViewer()
  const [isAdminOpen, setIsAdminOpen] = useState(false)
  const [promptPrefill, setPromptPrefill] = useState<{ text: string; nonce: number } | null>(null)

  // Initial load of conversations
  useEffect(() => {
    loadConversations()
  }, [loadConversations])

  // On opening, and after every chat turn, also a failed one: the calls made until then are charged
  const { credit, refreshCredit } = useCredit()
  useEffect(() => {
    if (isLoading) return
    refreshCredit()
    if (IS_LOCAL_APP) refreshDocuments() // a question may have downloaded filings
  }, [isLoading, refreshCredit, refreshDocuments])

  // Navigation handlers
  const handleSelectConversation = (convId: string) => {
    setIsAdminOpen(false)
    filingViewer.close()
    setActiveConversationId(convId)
    if (window.innerWidth < 768) {
      setIsSidebarOpen(false)
    }
  }

  const handleNewChat = () => {
    setIsAdminOpen(false)
    filingViewer.close()
    setActiveConversationId(null)
    if (window.innerWidth < 768) {
      setIsSidebarOpen(false)
    }
  }

  return (
    <div className="flex h-screen bg-canvas text-fg overflow-hidden">
      {/* Left Research Dossiers Sidebar */}
      <ConversationSidebar
        conversations={conversations}
        activeConversationId={activeConversationId}
        isOpen={isSidebarOpen}
        onToggle={() => setIsSidebarOpen((prev) => !prev)}
        onSelectConversation={handleSelectConversation}
        onNewChat={handleNewChat}
        onDeleteConversation={deleteConversationItem}
      />

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col h-screen overflow-hidden min-w-0">
        {/* Top Header */}
        <Header
          user={user}
          credit={credit}
          onLogOut={onLogOut}
          onToggleAdmin={() => {
            filingViewer.close()
            setIsAdminOpen((prev) => !prev)
          }}
          isAdminOpen={isAdminOpen}
          onToggleSidebar={() => setIsSidebarOpen((prev) => !prev)}
          isSidebarOpen={isSidebarOpen}
          documentsCount={documents.length}
          backendStatus={backendStatus}
        />

        {isAdminOpen && <AdminPage onClose={() => setIsAdminOpen(false)} />}

        {/* Main Research Workspace: hidden, not removed, behind the admin page, so a typed draft stays */}
        <main className={`flex-1 flex-col justify-between overflow-hidden relative ${isAdminOpen ? 'hidden' : 'flex'}`}>
          {/* Memorandum Feed */}
          <ChatWindow
            messages={messages}
            isLoading={isLoading}
            activeMilestones={activeMilestones}
            onOpenSource={filingViewer.openSource}
            onSelectPrompt={(text) => setPromptPrefill({ text, nonce: Date.now() })}
          />

          <CreditBanner credit={credit} />

          {/* Bottom Analyst Command Bar */}
          <ChatInput
            onSendMessage={sendMessage}
            isLoading={isLoading}
            onDocumentIngested={refreshDocuments}
            onUploadEnded={refreshCredit}
            prefill={promptPrefill}
          />
        </main>
      </div>

      {/* Right-hand 10-K viewer for clicked citations */}
      <FilingViewerPanel viewer={filingViewer} />
    </div>
  )
}

export default App
