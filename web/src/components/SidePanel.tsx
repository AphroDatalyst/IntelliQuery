import type { Citation, Conversation, Message } from "../types";
import { sourceLabel } from "./Chat";
import { CitationViewer } from "./CitationViewer";

export type PanelTab = "history" | "sources";

interface Props {
  tab: PanelTab;
  onTab: (tab: PanelTab) => void;
  conversations: Conversation[];
  conversationId: string | null;
  onOpenConversation: (id: string) => void;
  onNewConversation: () => void;
  onDeleteConversation: (conversation: Conversation) => void;
  sourceMessage: Message | null;
  cited: Citation | null;
  onCite: (citation: Citation, messageId: string) => void;
  onCloseSource: () => void;
}

/** The right-hand column: past conversations, or the pages behind an answer. */
export function SidePanel(props: Props) {
  const { tab, sourceMessage, cited, conversations } = props;
  const citations = sourceMessage?.citations ?? [];

  return (
    <aside className="panel" aria-label="History and sources">
      <nav className="panel-tabs">
        {(["history", "sources"] as const).map((name) => (
          <button
            key={name}
            className={tab === name ? "tab active" : "tab"}
            aria-pressed={tab === name}
            onClick={() => props.onTab(name)}
          >
            {name === "history" ? "History" : `Sources (${citations.length})`}
          </button>
        ))}
      </nav>

      {tab === "history" ? (
        <div className="panel-body">
          <button onClick={props.onNewConversation}>+ New chat</button>
          {conversations.length === 0 && <p className="hint">Your past chats appear here.</p>}
          <ul className="list">
            {conversations.map((conversation) => (
              <li
                key={conversation.id}
                className={conversation.id === props.conversationId ? "item active" : "item"}
              >
                <button
                  className="item-button"
                  title={conversation.title ?? undefined}
                  onClick={() => props.onOpenConversation(conversation.id)}
                >
                  {conversation.title ?? "Untitled"}
                </button>
                <button
                  className="icon danger"
                  title="Delete chat"
                  aria-label={`Delete chat ${conversation.title ?? ""}`}
                  onClick={() => {
                    if (window.confirm("Delete this chat? This cannot be undone.")) {
                      props.onDeleteConversation(conversation);
                    }
                  }}
                >
                  ×
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : (
        <>
          {citations.length === 0 && (
            <div className="panel-body">
              <p className="hint">The pages behind each answer are listed here.</p>
            </div>
          )}
          <ul className="source-list">
            {sourceMessage &&
              citations.map((citation) => (
                <li key={citation.marker}>
                  <button
                    className={cited?.chunk_id === citation.chunk_id ? "source active" : "source"}
                    onClick={() => props.onCite(citation, sourceMessage.id)}
                  >
                    <span className="source-marker">{citation.marker}</span>
                    <span className="source-name">{sourceLabel(citation)}</span>
                    {citation.modality !== "text" && (
                      <span className="source-kind">{citation.modality}</span>
                    )}
                  </button>
                </li>
              ))}
          </ul>
          {cited && <CitationViewer citation={cited} onClose={props.onCloseSource} />}
        </>
      )}
    </aside>
  );
}
